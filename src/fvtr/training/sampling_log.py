"""Persist rejected training windows without logging DataLoader prefetch twice."""

import json


def record_geometry_sampling(publisher, batch, *, session, rank, step, micro):
    records = [json.loads(raw) for raw in batch.get("geometry_sampling", []) if raw]
    if records:
        with publisher.lock:
            with (publisher.source / "geometry_sampling.jsonl").open(
                "a", encoding="utf-8"
            ) as out:
                for record in records:
                    event = dict(
                        session=session,
                        rank=rank,
                        planned_step=step,
                        micro=micro,
                        **record,
                    )
                    line = json.dumps(event, ensure_ascii=False)
                    out.write(line + "\n")
                    print("[geometry resampling] " + line, flush=True)
    return len(records), sum(len(record["rejected"]) for record in records)
