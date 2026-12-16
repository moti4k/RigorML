"""Rebuild a separate publisher snapshot without mutating historical evidence."""

import json
from pathlib import Path
import sys
from ml_system.auto import frontier as f

HERE = Path(__file__).parent


def read(folder, number, expected):
    p = folder / f"v{number}.html"
    if not p.exists():
        with f.urlopen(f"{f.BASE}v{number}/", timeout=40) as r:
            raw = r.read(f.MAX_BYTES + 1)
        if f.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Different volume {number}")
        with p.open("xb") as h:
            h.write(raw)
    if f.seal.sha(p) != expected:
        raise ValueError(f"Cached volume changed {number}")
    return p


def check(folder):
    folder.mkdir(exist_ok=True, parents=True)
    spec = json.loads((HERE / "coverage.json").read_bytes())
    files = [read(folder, n, sha) for n, sha in spec["included"].items()]
    if f.build(files) != f.SUPPLEMENT.read_bytes():
        raise ValueError("Rebuilt publisher snapshot differs")
    core = json.loads(f.INDEX.read_bytes())
    more = json.loads(f.SUPPLEMENT.read_bytes())
    all_rows = f.combined(core, more)
    if len(all_rows["records"]) != spec["total"] or set(spec["excluded"]) & set(
        spec["included"]
    ):
        raise ValueError("Coverage mismatch")
    print(len(all_rows["records"]), f.seal.sha(f.SUPPLEMENT))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
