"""Keep all repair nodes alive until every shard and both audit copies finish."""

import json

from .artifacts import atomic_json
from .experiment import read_optional_json
from .preparation import PreparationExchange
from .storage import join


class RepairExchange(PreparationExchange):
    def start(self, rank):
        if read_optional_json(
            self.storage, join(self.root, f"node{rank}"), "status.json"
        ):
            raise ValueError("Repair job ID was already used; choose a new job ID")
        self.status(rank, "running")

    def status(self, rank, state, error=None):
        path = self.local / f"node{rank}/status.json"
        atomic_json(path, dict(**self.identity, status=state, error=error))
        self.storage.copy(str(path), join(self.root, f"node{rank}/status.json"))

    def complete(self, rank, publisher, names, contract):
        # A done marker is visible only after both audit destinations succeeded.
        publisher.publish()
        self.publish(
            f"done{rank}",
            files={
                name: publisher.source / name for name in ("run.json", "summary.json")
            },
        )
        summaries = []
        for peer in range(self.nodes):
            files = self.fetch(f"done{peer}", self.local / f"peer{peer}")
            run = json.loads(files["run.json"].read_text(encoding="utf-8"))
            summary = json.loads(files["summary.json"].read_text(encoding="utf-8"))
            assigned = names[peer :: self.nodes]
            if (
                run["contract"] != dict(contract, node_rank=peer)
                or run["assigned_scenes"] != assigned
                or summary["assigned"] != len(assigned)
                or summary["processed"] != len(assigned)
            ):
                raise ValueError(
                    f"Repair shard {peer} contract or scene coverage differs"
                )
            summaries.append(summary)
        result = dict(
            nodes=self.nodes,
            scenes=len(names),
            complete=all(s["complete"] for s in summaries),
            scope="declared payload repair only; not a training manifest",
            shards=summaries,
        )
        atomic_json(publisher.source / "global_summary.json", result)
        publisher.publish()
        self.publish(f"ack{rank}")
        for peer in range(self.nodes):
            self.wait(f"ack{peer}")
        self.status(rank, "complete")
        return result
