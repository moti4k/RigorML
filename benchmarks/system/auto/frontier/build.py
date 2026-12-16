"""Recreate and check the title-term graph against pinned publisher pages."""

from pathlib import Path
import sys
from urllib.request import urlopen
import json
from ml_system.auto import frontier as f


def check(folder):
    folder.mkdir(exist_ok=True, parents=True)
    doc = json.loads(f.INDEX.read_bytes())
    files = []
    for number, v in doc["volumes"].items():
        path = folder / f"v{number}.html"
        if not path.exists():
            with urlopen(f"{f.BASE}v{number}/", timeout=40) as r:
                body = r.read(f.MAX_BYTES + 1)
            if f.sha256(body).hexdigest() != v["raw"]:
                raise ValueError("Publisher page changed " + number)
            with path.open("xb") as dest:
                dest.write(body)
        files.append(path)
    if f.build(files) != f.INDEX.read_bytes():
        raise ValueError("Index changed")
    print(len(doc["records"]), f.seal.sha(f.INDEX))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
