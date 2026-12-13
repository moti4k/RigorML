"""Rebuild a quota-limited sample of public competition notebooks from Meta Kaggle."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import csv
import gzip
import json
from pathlib import Path
import re
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from ml_system.campaign.harvest import RESTRICTED
from ml_system.campaign.techniques import LIMIT


def rankings(path):
    users = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.reader(stream):
            # Also accept a streaming projection of columns 2, 3 and 7.
            user, track, rank = row if len(row) == 3 else (row[1], row[2], row[6])
            if track in ("Scripts", "Competitions") and rank.isdigit() and 1 <= int(rank) <= 250:
                users[user][track] = int(rank)
    return users


def sample(meta, ranks):
    """Cover authors independently. Count multi-source kernels against every tag."""
    csv.field_size_limit(32 << 20)
    with (meta / "Competitions.csv").open(newline="") as stream:
        contests = {r["Id"]: r["Slug"] for r in csv.DictReader(stream)}
    candidates = {}
    with (meta / "Kernels.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            user = row["AuthorUserId"]
            key = row["CurrentKernelVersionId"]
            if user in ranks and key and row["MadePublicDate"] and not RESTRICTED.search(row["CurrentUrlSlug"]):
                candidates[key] = (user, int(row["TotalVotes"] or 0), int(row["Id"]))
    tags = defaultdict(set)
    with (meta / "KernelVersionCompetitionSources.csv").open(newline="") as stream:
        for _, version, contest in csv.reader(stream):
            if version in candidates:
                tags[version].add(contests.get(contest, ""))
    counts, per_source = Counter(), Counter()
    picks = []
    for key in sorted(tags, key=lambda k: (-candidates[k][1], int(k))):
        user, votes, kernel = candidates[key]
        if counts[user] >= 24 or any(
            per_source[user, c] >= 2 or not re.fullmatch(r"[\w.-]+", c) or RESTRICTED.search(c)
            for c in tags[key]
        ):
            continue
        counts[user] += 1
        per_source.update((user, c) for c in tags[key])
        picks.append(dict(version=int(key), kernel=kernel, ranks=ranks[user], votes=votes,
                          contests=sorted(tags[key]), slot=counts[user]))
    return sorted(picks, key=lambda p: (p["slot"], -p["votes"], p["version"]))


def url(version):
    return f"https://www.kaggle.com/kernels/scriptcontent/{int(version)}/download"


def fetch(version, cache, stop):
    """Fetch public source only. Never import or execute the response."""
    dest = cache / f"{version}.gz"
    if stop.is_set():
        return "paused"
    try:
        with urlopen(url(version), timeout=35) as response:
            if "html" in response.headers.get_content_type():
                return "html"
            raw = response.read(LIMIT + 1)
    except HTTPError as exc:
        if exc.code in (429, 503):
            stop.set()
        return f"http-{exc.code}"
    except (TimeoutError, OSError, URLError):
        return "connection"
    if not raw or len(raw) > LIMIT:
        return "size"
    if raw.lstrip().lower().startswith((b"<html", b"<!doctype", b"<?xml")):
        return "html"
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(gzip.compress(raw, 1, mtime=0))
    tmp.replace(dest)
    return "saved"


def download(picks, cache, *, coverage=False):
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    log = cache / "status.jsonl"
    seen = dict(json.loads(line) for line in log.read_text().splitlines()) if log.exists() else {}
    if coverage:
        # Resume only after a cooldown. Fill missing authors before sampling more programs.
        def author(row):
            return tuple(sorted(row["ranks"].items()))

        covered = set()
        for file in cache.glob("*.json"):
            row = json.loads(file.read_bytes())
            if row["status"] == "analyzed":
                covered.add(author(row))
        subset = []
        for pick in picks:
            key = author(pick)
            if key not in covered and pick["version"] not in seen:
                covered.add(key)
                subset.append(pick)
        picks = subset
    tasks = iter(p["version"] for p in picks if not (cache / f"{p['version']}.gz").exists()
                 and seen.get(p["version"], "connection") in ("connection", "http-503", "http-429", "paused", "saved"))
    pending, stop = {}, threading.Event()
    status = Counter()
    workers = 1 if coverage else 4
    with log.open("a") as out, ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while len(pending) < workers and not stop.is_set() and (key := next(tasks, None)) is not None:
                pending[pool.submit(fetch, key, cache, stop)] = key
                time.sleep(2.2 if coverage else 0.8)
            if not pending:
                break
            for f in wait(pending, return_when=FIRST_COMPLETED).done:
                state = f.result()
                status[state] += 1
                print(json.dumps([pending.pop(f), state]), file=out, flush=True)
                if status.total() % 100 == 0:
                    print(dict(status), flush=True)
    print(dict(status), flush=True)
    if stop.is_set():
        raise SystemExit("Service asked to slow down. Stop and resume later.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta", type=Path)
    parser.add_argument("--ranks", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--coverage", action="store_true", help="One untried source per missing author")
    parser.add_argument("--selection", type=Path, help="Local published status ledger for exact replay")
    args = parser.parse_args()
    ranks = rankings(args.ranks or args.meta / "UserAchievements.csv")
    picks = sample(args.meta, ranks)
    print(len(ranks), "users,", len(picks), "versions", flush=True)
    (args.meta / "selection.json").write_text(json.dumps(picks, sort_keys=True))
    if args.selection:
        with gzip.open(args.selection) as stream:
            receipt = [json.loads(line) for line in stream]
        if len(receipt) != len(picks) or any(
                any(item[k] != v for k, v in p.items()) for p, item in zip(picks, receipt, strict=True)):
            raise ValueError("Selection metadata differs from the publication")
        (args.meta / "published.json").write_text(json.dumps(receipt))
        picks = [p for p, row in zip(picks, receipt, strict=True) if "sha256" in row]
        print(len(picks), "published downloads")
    if args.download:
        download(picks, args.meta / "public-code", coverage=args.coverage)
        if args.selection:
            from hashlib import sha256
            for row in receipt:
                if "sha256" in row:
                    file = args.meta / "public-code" / f"{row['version']}.gz"
                    if sha256(gzip.decompress(file.read_bytes())).hexdigest() != row["sha256"]:
                        raise ValueError(f"Different content at version {row['version']}")


if __name__ == "__main__":
    main()
