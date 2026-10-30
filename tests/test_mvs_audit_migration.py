"""Only fully verified, exact-policy v1 scene evidence may seed the v2 audit."""

import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import OpenEXR
import test_mvs_experiment as preparation_fixture

from fvtr.io import mvs_experiment as mvs
from fvtr.io.artifacts import atomic_json


class MVSAuditMigrationTest(unittest.TestCase):
    setUp = preparation_fixture.MVSPreparationTest.setUp
    audit = preparation_fixture.MVSPreparationTest.audit

    def save_legacy(self, row):
        identity = row["identity"]
        relative = (
            f"preparation-cache/{identity['recipe_sha256']}/"
            f"{identity['scene_id']}/{identity['metadata_sha256']}.json"
        )
        row = mvs._seal(row)
        for root in (self.local, *(Path(root) for root in self.roots)):
            atomic_json(root / relative, row)
        return row

    def seed_legacy(self):
        # Finite, nonpositive pixels already passed v1 and must remain masked.
        depth = np.full((24, 32), 2, dtype=np.float32)
        depth[0, :2] = [0, -1]
        with OpenEXR.File({}, {"Y": depth}) as exr:
            exr.write(str(self.source / "0000" / "depth" / "0000.exr"))
        legacy = copy.deepcopy(self.recipe)
        legacy["builder_version"] = 1
        legacy.pop("depth_validity")
        report = mvs.audit_shard(self.storage, self.roots, self.local, legacy, 0, 1, 1)
        self.assertEqual(report["status"], "verified")
        rows = {}
        for row in report["scenes"]:
            for frame in row["frame_audit"]:
                frame.pop("pixel_counts")
            rows[row["scene"]["id"]] = json.loads(json.dumps(self.save_legacy(row)))
        return legacy, rows

    def test_exact_legacy_success_reuses_pixels_and_preserves_provenance(self):
        legacy, old_rows = self.seed_legacy()
        with patch.object(
            mvs, "_audit_scene", side_effect=AssertionError("must reuse v1 evidence")
        ) as decode:
            report = self.audit()
        decode.assert_not_called()
        self.assertEqual(report["status"], "verified")
        self.assertEqual(len(report["scenes"]), 2)
        for row in report["scenes"]:
            old = old_rows[row["scene"]["id"]]
            self.assertEqual(row["scene"], old["scene"])
            self.assertEqual(row["anchors"], old["anchors"])
            self.assertEqual(row["pair_geometry"], old["pair_geometry"])
            self.assertEqual(
                row["audit_migration"],
                {
                    "source_recipe_sha256": mvs.fingerprint(legacy),
                    "source_content_sha256": old["content_sha256"],
                    "policy": "reuse_stricter_fully_finite_v1_evidence",
                },
            )
            self.assertEqual(
                row["identity"]["recipe_sha256"], mvs.fingerprint(self.recipe)
            )
            self.assertEqual(row, mvs._seal(row))
            for frame in row["frame_audit"]:
                nonpositive = (
                    int(row["scene"]["id"] == "0000" and frame["frame_id"] == "0000")
                    * 2
                )
                self.assertEqual(
                    frame["pixel_counts"],
                    {
                        "total": 768,
                        "valid": 768 - nonpositive,
                        "nan": 0,
                        "positive_inf": 0,
                        "negative_inf": 0,
                        "finite_nonpositive": nonpositive,
                    },
                )
                mvs._validate_depth_statistics(frame, self.recipe)
            relative = (
                f"preparation-cache/{mvs.fingerprint(self.recipe)}/"
                f"{row['scene']['id']}/{row['scene']['metadata_sha256']}.json"
            )
            for root in (self.local, *(Path(root) for root in self.roots)):
                self.assertEqual(json.loads((root / relative).read_text()), row)

    def test_changed_recipe_does_not_reuse_other_policy_evidence(self):
        self.seed_legacy()
        original = copy.deepcopy(self.recipe)
        for key, value in (("min_valid_fraction", 0.2), ("max_stride", 7)):
            with self.subTest(field=key):
                self.recipe = dict(copy.deepcopy(original), **{key: value})
                with patch.object(
                    mvs, "_audit_scene", wraps=mvs._audit_scene
                ) as decode:
                    report = self.audit()
                self.assertEqual(report["status"], "verified")
                self.assertEqual(decode.call_count, 2)
                self.assertTrue(
                    all("audit_migration" not in row for row in report["scenes"])
                )

    def test_invalid_legacy_evidence_fails_without_silent_reaudit(self):
        _, originals = self.seed_legacy()

        def change_status(row):
            row["status"] = "failed"

        def change_finite(row):
            row["frame_audit"][0]["finite_fraction"] = 0.99

        def remove_frame(row):
            row["frame_audit"].pop()

        def change_payload(row):
            row["frame_audit"][0]["payload_sha256"]["depth"] = "0" * 64

        def change_camera(row):
            row["frame_audit"][0]["camera_sha256"] = "0" * 64

        def change_fraction(row):
            row["frame_audit"][0]["valid_fraction"] = 0.001

        for mutate in (
            change_status,
            change_finite,
            remove_frame,
            change_payload,
            change_camera,
            change_fraction,
        ):
            with self.subTest(reason=mutate.__name__):
                for old in originals.values():
                    row = copy.deepcopy(old)
                    mutate(row)
                    self.save_legacy(row)
                with patch.object(mvs, "_audit_scene") as decode:
                    report = self.audit()
                decode.assert_not_called()
                self.assertEqual(report["status"], "failed")
                self.assertEqual(len(report["failures"]), 2)
                self.assertEqual(report["scenes"], [])
                self.assertTrue(
                    all(
                        failure["kind"] == "fatal_no_exclusion"
                        for failure in report["failures"]
                    )
                )


if __name__ == "__main__":
    unittest.main()
