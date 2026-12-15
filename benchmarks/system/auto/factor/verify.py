"""Recheck immutable source files as data. Never import or execute a retrieved file."""

import hashlib
import json
from pathlib import Path
import sys
import urllib.request

from ml_system.trading import library


def verify(cache, fetch=False):
    found = {}
    for card in library()[0]:
        for ref in card.get("contrast", {}).get("files", []):
            digest = ref["sha256"]
            url = (
                ref["url"]
                .split("#", 1)[0]
                .replace("https://github.com/", "https://raw.githubusercontent.com/")
                .replace("/blob/", "/", 1)
            )
            path = cache / digest
            if not path.exists() and fetch:
                with urllib.request.urlopen(url, timeout=30) as response:
                    data = response.read(12_000_000)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"Unexpected digest for {url}")
                path.write_bytes(data)
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected file in {path}")
            text = data.decode("utf-8-sig", errors="replace")
            if ref["view"] == "code cells":
                text = "\n".join(
                    "".join(i["source"])
                    for i in json.loads(text)["cells"]
                    if i["cell_type"] == "code"
                )
            lines = text.splitlines()
            start, end = ref["span"]
            if end > len(lines) or not any(s.strip() for s in lines[start - 1 : end]):
                raise ValueError(f"Invalid region for {url}")
            found.setdefault(digest, []).append((card["id"], start, end))
    return dict(unique_files=len(found), locations=sum(map(len, found.values())))


if __name__ == "__main__":
    cache = Path("sources")
    cache.mkdir(exist_ok=True)
    print(verify(cache, fetch="--fetch" in sys.argv))
