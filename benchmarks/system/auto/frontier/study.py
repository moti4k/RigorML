"""Partial title completion in new volumes, holding out each query's masked term."""

from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
from ml_system.auto import frontier as f


def run(bank, targets):
    total = Counter()
    for key, words in targets.items():
        w = set(words)
        eligible = sorted(t for t in w if len(bank.postings.get(t, ())) >= 5)
        if len(eligible) < 3:
            total["excluded"] += 1
            continue
        target = min(eligible, key=lambda t: sha256((key + "/" + t).encode()).digest())
        visible = w - {target}
        ranked = bank.rank(visible, hide=w)
        arms = dict(
            common=[t for t in bank.common[: 10 + len(w)] if t not in w - {target}],
            first=bank.suggest(ranked, visible, 1),
            multi=bank.suggest(ranked, visible),
        )
        total["eligible"] += 1
        for arm, items in arms.items():
            total[arm + "_hit"] += int(target in items[:10])
            total[arm + "_rr"] += (
                1 / (1 + items.index(target)) if target in items[:10] else 0
            )
        diff = int(target in arms["multi"][:10]) - int(target in arms["first"][:10])
        total[{-1: "loss", 0: "tie", 1: "win"}[diff]] += 1
    for k in ("common", "first", "multi"):
        for m in ["hit", "rr"]:
            total[k + "_" + m + "_rate"] = total[k + "_" + m] / total["eligible"]
    return dict(total)


if __name__ == "__main__":
    rows = json.loads(f.INDEX.read_bytes())["records"]
    bank = f.Frontier(
        {k: v for k, v in rows.items() if k.startswith(("v202/", "v235/"))}
    )
    out = dict(
        index=f.seal.sha(f.INDEX),
        plan=f.seal.sha(Path(__file__).with_name("PROTOCOL.md")),
        size=len(bank.rows),
    )
    for volume in ["v267", "v258"]:
        out[volume] = run(
            bank, {k: v for k, v in rows.items() if k.startswith(volume + "/")}
        )
    print(f.seal.encode(out).decode().strip())
