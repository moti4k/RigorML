"""Build a local CPU campaign from an existing Auto classification or regression card."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        from hashlib import file_digest

        return file_digest(f, "sha256").hexdigest()


def make(data, card, active, reserve, deadline=None):
    raw = card.read_bytes()
    spec = json.loads(raw)
    if spec["domain"] != "table" or spec["contract"]["metric"] not in (
        "log_loss",
        "rmse",
    ):
        raise ValueError("This example accepts table log_loss or RMSE")
    host = dict(threads=1, ram_gib=3, gpus=0, vram_gib=0)
    runner = dict(
        data_sha256=digest(data), card_sha256=sha256(raw).hexdigest(), workers=1
    )
    ctx = dict(
        domain="table",
        family=spec["family"],
        metric=spec["contract"]["metric"],
        direction="min",
        baseline="local-card",
    )
    plan = dict(
        context=ctx,
        active_seconds=active,
        reserve_seconds=reserve,
        mode="quality",
        hosts=dict(local=host),
        history="local",
        candidates=[],
    )
    if deadline:
        plan["deadline"] = deadline
    for effort in ("card", "quality"):
        if effort == "quality" and spec["trials"] < 3 + int(
            bool(spec.get("specialist"))
        ):
            continue
        plan["candidates"].append(
            dict(
                id=effort,
                branch=effort,
                method="run." + effort,
                host="local",
                **host,
                required=effort == "card",
                runner=dict(runner, effort=effort),
                seconds=int(spec["seconds"]) + 30,
                prior_win=0.2,
                upside=1,
            )
        )
    return plan


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("card", type=Path)
    cli.add_argument("plan", type=Path)
    cli.add_argument("--active", type=int, required=True)
    cli.add_argument("--reserve", type=int, required=True)
    cli.add_argument("--deadline")
    a = cli.parse_args()
    with a.plan.open("x") as stream:
        json.dump(
            make(a.data, a.card, a.active, a.reserve, a.deadline), stream, indent=2
        )
        stream.write("\n")
