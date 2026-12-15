"""Extract development-only trial evidence from the original, receipt-checked decisions."""

from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile

from ml_system.auto.seal import encode
from ml_system.idea_memory import identity, verdict

HERE = Path(__file__).parent
LOCKS = HERE.parent / "effort" / "locks"
OUTPUT = HERE.parents[3] / "ml_system" / "auto" / "comparisons.json"


def sources():
    for name, prefix in (
        ("extra-frozen", "extra/{}"),
        ("transfer", "forward/batch/{}/quality11"),
    ):
        for i, case in enumerate(
            json.loads((LOCKS / (name + ".json")).read_bytes())["cases"]
        ):
            entry = case if name == "extra-frozen" else case["arms"]["quality11"]
            yield prefix.format(i) + "/decision.json", entry["receipt"]


def extract(archive):
    blocks = []
    seen = set()
    with tarfile.open(archive, "r:gz") as tar:
        for path, digest in sources():
            member = tar.getmember(path)
            if not member.isfile() or member.size > 2_000_000:
                raise ValueError("Unexpected archive member")
            data = tar.extractfile(member).read()
            if sha256(data).hexdigest() != digest:
                raise ValueError("Unverified decision")
            record = json.loads(data)
            if record["over_budget"]:
                raise ValueError("Overrun")
            d = record["decision"]
            rows = list(d["comparisons"])
            if not rows:
                continue
            common = {
                k: rows[0][k]
                for k in (
                    "domain",
                    "metric",
                    "direction",
                    "family",
                    "report",
                    "split_sha256",
                    "panel",
                    "traits",
                )
            }
            # This is the final extra stack against its own ordinary incumbent on the same check.
            pair = d["effort"].get("paired")
            if pair and pair["half_width"] is not None:
                rows.append(
                    dict(
                        common,
                        baseline="arena16-ordinary8",
                        method="quality11.stack",
                        control=pair["control"],
                        candidate=pair["candidate"],
                        half_width=pair["half_width"],
                        margin=0.005 * max(0.0, pair["control"]),
                    )
                )
            entries = []
            for row in rows:
                verdict(row)
                if any(row[k] != v for k, v in common.items()) or identity(row) in seen:
                    raise ValueError("Invalid trial group")
                seen.add(identity(row))
                entries.append({k: v for k, v in row.items() if k not in common})
            blocks.append(dict(receipt=digest, common=common, trials=entries))
    return blocks


if __name__ == "__main__":
    blocks = extract(sys.argv[1])
    OUTPUT.write_bytes(encode(blocks))
    print(
        len(blocks),
        len({b["common"]["family"] for b in blocks}),
        sum(len(b["trials"]) for b in blocks),
    )
