from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from fvtr.io.artifacts import atomic_json, sha256
from fvtr.io.preparation import PreparationExchange, merge_audits, merge_verification
from fvtr.io.storage import Storage
from test_cluster_inputs import FILES, fixture, script


def audit_shard(rank, nodes, source):
    rows = source["scenes"][rank::nodes]
    return dict(
        **{k: v for k, v in source.items() if k != "scenes"},
        scenes=rows,
        excluded=[],
        audit_scope=dict(
            shard_index=rank,
            num_shards=nodes,
            selected_ids=[r["id"] for r in rows],
            selection_scenes=len(source["scenes"]),
            selection_sha256="same-global-catalog",
            protocol_sha256="same-audit",
        ),
    )


class ParallelPreparationTest(unittest.TestCase):
    def test_all_three_nodes_audit_and_verify_then_reuse_on_two_nodes(self):
        module = script("ensure_experiment.py")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            recipe = fixture(source)
            pilot = root / "deps/manifests/dl3dv_pilot32.json"
            atomic_json(pilot, {"test_only": True})
            recipe.update(
                pilot_sha256=sha256(pilot), samples_per_scene=3, source_run="unused"
            )
            source_manifest = json.loads((source / FILES[0]).read_text())
            calls = []

            def child(command, **kwargs):
                name = Path(command[1]).name
                arg = lambda key: command[command.index(key) + 1]
                rank = int(arg("--shard-index")) if "--shard-index" in command else None
                calls.append((name, rank))
                if name == "audit_dl3dv.py":
                    atomic_json(
                        arg("--output"),
                        audit_shard(rank, int(arg("--num-shards")), source_manifest),
                    )
                elif name == "build_eval_windows.py":
                    protocol = json.loads((source / FILES[1]).read_text())
                    protocol.pop("verification")
                    protocol["manifest_sha256"] = sha256(arg("--manifest"))
                    atomic_json(arg("--output"), protocol)
                elif name == "verify_eval_windows.py":
                    self.assertIn("--report-only", command)
                    atomic_json(
                        arg("--report"),
                        dict(
                            status="verified",
                            source_windows_sha256=sha256(arg("--windows")),
                            shard_index=rank,
                            num_shards=int(arg("--num-shards")),
                            verified_indices=[0] if rank == 0 else [],
                            rejected=[],
                        ),
                    )
                elif name == "export_adapter.py":
                    destination = Path(arg("--output"))
                    destination.mkdir(parents=True)
                    for filename in FILES[2:]:
                        shutil.copyfile(
                            source / filename, destination / Path(filename).name
                        )
                elif name == "package_experiment.py":
                    local = Path(arg("--local"))
                    atomic_json(
                        local / "bundle.json",
                        dict(
                            schema="fvtr-experiment-v1",
                            files=[
                                dict(path=n, sha256=sha256(local / n)) for n in FILES
                            ],
                        ),
                    )
                else:
                    self.fail(name)

            roots = [str(root / "primary"), str(root / "mirror")]

            def run(rank, nodes, job):
                return module.ensure_inputs(
                    root / f"{job}-node{rank}",
                    roots,
                    recipe,
                    root / "deps",
                    rank,
                    build=True,
                    backend="local",
                    workers=1,
                    timeout=10,
                    interval=0.01,
                    status_root=str(root / job),
                    nodes=nodes,
                )

            with patch.object(module.subprocess, "run", side_effect=child):
                with ThreadPoolExecutor(max_workers=3) as pool:
                    ready = list(pool.map(lambda r: run(r, 3, "job-a"), range(3)))
                self.assertEqual(ready, [ready[0]] * 3)
                for script_name in ("audit_dl3dv.py", "verify_eval_windows.py"):
                    self.assertEqual(
                        sorted(r for n, r in calls if n == script_name), [0, 1, 2]
                    )
                self.assertEqual(sum(n == "export_adapter.py" for n, _ in calls), 1)
                self.assertTrue((root / "job-a/release.json").exists())
                first_calls = list(calls)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    reused = list(pool.map(lambda r: run(r, 2, "job-b"), range(2)))
                self.assertEqual(reused, [ready[0]] * 2)
                self.assertEqual(calls, first_calls)

    def test_merges_reject_missing_duplicate_and_mismatched_shards(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            recipe = fixture(root)
            source = json.loads((root / FILES[0]).read_text())
            audits = [audit_shard(i, 3, source) for i in range(3)]
            self.assertEqual(len(merge_audits(audits, recipe)["scenes"]), 1)
            duplicate = copy.deepcopy(audits)
            duplicate[1]["scenes"] = copy.deepcopy(audits[0]["scenes"])
            with self.assertRaises(ValueError):
                merge_audits(duplicate, recipe)
            with self.assertRaises(ValueError):
                merge_audits(audits[:2], recipe)
            reports = [
                dict(
                    status="verified",
                    source_windows_sha256="x",
                    shard_index=i,
                    num_shards=3,
                    verified_indices=[i],
                    rejected=[],
                )
                for i in range(3)
            ]
            protocol = dict(windows=[{}, {}, {}])
            self.assertTrue(
                merge_verification(protocol, reports, "x")["verification"][
                    "all_windows_decoded"
                ]
            )
            reports[2]["verified_indices"] = [1]
            with self.assertRaises(ValueError):
                merge_verification(protocol, reports, "x")

    def test_any_node_failure_reaches_waiters_and_checksum_detects_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            exchange = PreparationExchange(
                Storage("local"),
                str(root / "shared"),
                root / "cache",
                {},
                3,
                timeout=1,
                interval=0.01,
            )
            data = root / "data.json"
            data.write_text("valid")
            marker = exchange.publish("audit", files={"data.json": data})
            (root / "shared" / marker["files"][0]["path"]).write_text("corrupt")
            with self.assertRaises(OSError):
                exchange.fetch("audit", root / "download")
            atomic_json(
                root / "shared/node2/status.json",
                dict(
                    recipe_sha256=exchange.identity["recipe_sha256"],
                    status="failed",
                    error="test failed node",
                ),
            )
            with self.assertRaisesRegex(RuntimeError, "node 2 failed"):
                exchange.wait("missing")


if __name__ == "__main__":
    unittest.main()
