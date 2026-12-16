"""Opt-in public checks for already reviewed repository and paper references."""

import argparse
import base64
from hashlib import sha1, sha256
import json
from pathlib import Path
import re
import subprocess
from time import sleep
from urllib.parse import quote
from urllib.request import urlopen

from ml_system import methods, papers
from ml_system.auto import catalog


def file_bytes(doc):
    data = base64.b64decode(doc["content"])
    if (
        sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        != doc["sha"]
    ):
        raise ValueError("Unexpected Git blob")
    return data


def github(endpoint):
    p = subprocess.run(
        ["gh", "api", "--hostname", "github.com", endpoint],
        capture_output=True,
        timeout=35,
    )
    if p.returncode:
        if b"HTTP 404" in p.stderr:
            return None
        raise OSError("GitHub request failed")
    return json.loads(p.stdout)


def check_source(card, fetch=github):
    owner, path = card["repo"], card["path"]
    sha = card["commit"]
    if (
        not re.fullmatch(r"[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+", owner)
        or not re.fullmatch("[0-9a-f]{40}", sha)
        or any(p in {"", ".", ".."} for p in (owner + "/" + path).split("/"))
    ):
        raise ValueError("Unexpected source address")
    impl = fetch(f"repos/{owner}/contents/{quote(path)}?ref={sha}")
    if (
        not impl
        or impl["path"] != path
        or sha256(file_bytes(impl)).hexdigest() != card["sha256"]
    ):
        raise ValueError("Implementation missing or changed")
    result = fetch(f"repos/{owner}/license?ref={sha}")
    previous = catalog.repo_note(card)
    if result is None:
        return "missing" if card["license_check"]["status"] == "404" else "changed"
    current = [
        (result.get("license") or {}).get("spdx_id") or "NOASSERTION",
        result["path"],
        sha256(file_bytes(result)).hexdigest(),
    ]
    if current != previous or result["sha"] != card["license_check"].get("blob"):
        return "changed"
    return "unclassified" if current[0] == "NOASSERTION" else "match"


def listing(key):
    if not re.fullmatch(r"\d{4}\.\d+", key):
        raise ValueError("Unexpected arXiv identifier")
    with urlopen("https://arxiv.org/abs/" + key, timeout=15) as result:
        text = result.read(2_000_000).decode("utf-8", errors="replace")
    matches = re.findall(r"\[v(\d+)\]", text)
    notice = re.search(r'<div class="abs-license">\s*<a href="([^"]+)"', text)
    if not matches or not notice:
        raise ValueError("Listing format changed")
    return max(map(int, matches)), notice[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--github",
        action="store_true",
        help="Recheck pinned files and license responses via gh",
    )
    parser.add_argument(
        "--arxiv",
        action="store_true",
        help="Check current public version and license links",
    )
    a = parser.parse_args()
    if not (a.github or a.arxiv):
        parser.error("Choose --github or --arxiv to make public requests")
    reports = {}
    if a.github:
        for row in methods.cards():
            if row["kind"] not in ("source", "stub"):
                continue
            try:
                status = check_source(row)
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                subprocess.TimeoutExpired,
            ):
                status = "review"
            reports[row["id"]] = status
    if a.arxiv:
        saved = json.loads(
            Path(catalog.__file__).with_name("paper_listings.json").read_bytes()
        )
        for key in papers.load():
            try:
                expected = saved[key]["latest_seen"], saved[key]["listing_license"]
                reports[key] = "match" if listing(key) == expected else "changed"
            except (ValueError, OSError, KeyError):
                reports[key] = "review"
            sleep(3.1)
    print(json.dumps(reports, indent=2))
    if any(v in {"review", "changed"} for v in reports.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
