"""Optional download of the original UCI CSV files. Keep them outside version control."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from .tasks import manifest


def fetch(root):
    root.mkdir(exist_ok=True)
    for spec in manifest():
        path = root / f"{spec['id']}.csv"
        if path.exists():
            body = path.read_bytes()
        else:
            url = f"https://archive.ics.uci.edu/static/public/{spec['id']}/data.csv"
            with urlopen(url, timeout=45) as r:
                body = r.read(8 * 1024**2)
        if sha256(body).hexdigest() != spec["sha256"]:
            raise ValueError(f"Different or incomplete dataset {spec['id']}")
        if not path.exists():
            with path.open("xb") as f:
                f.write(body)


if __name__ == "__main__":
    fetch(Path("raw"))
