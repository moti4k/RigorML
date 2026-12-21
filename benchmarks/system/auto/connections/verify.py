"""Replay the source-site checks. Optionally compare local publisher HTML to the frozen notes."""

import argparse
from hashlib import sha256
from html import unescape
from pathlib import Path
import re

from ml_system.auto import connections
from ml_system.campaign.expanded import Expanded


def abstract_digest(text, arxiv):
    if arxiv:
        section = (
            text.split('<blockquote class="abstract')[-1].split(">", 1)[1].split("</blockquote>")[0]
        )
    else:
        section = text.split('paper-abstract">')[-1].split("</section>")[0]
    normal = " ".join(unescape(re.sub("<.*?>", "", section, flags=re.S)).split())
    return sha256(normal.encode()).hexdigest()


def verify(examples, html=None):
    programs = Expanded()
    for key, record in examples["locations"].items():
        row = programs.get(key)
        if (
            row["code_sha256"] != record["code_sha256"]
            or row["url"] != record["url"]
            or any(row["steps"][int(k)] != site for k, site in record["sites"].items())
        ):
            raise ValueError(f"Unmatched source location in {key}")
    for u, r, v, count, key, i, j in examples["links"]:
        row = programs.get(key)
        if [i, j, r] not in row["edges"] or row["steps"][i][0] != u or row["steps"][j][0] != v:
            raise ValueError(f"Unmatched {r} in {key}")
    print(f"Matched {len(examples['links'])} dependencies in the checked notebook catalogue.")
    for u, r, v, s, w, count, key, i, j, k in examples["chains"]:
        row = programs.get(key)
        if (
            [i, j, r] not in row["edges"]
            or [j, k, s] not in row["edges"]
            or i == k
            or [row["steps"][pos][0] for pos in (i, j, k)] != [u, v, w]
        ):
            raise ValueError(f"Unmatched chain in {key}")
    print(f"Matched {len(examples['chains'])} three-call chains.")
    if html:
        briefs = connections.load(connections.DATA / "briefs.json")
        for paper in briefs:
            page = html / (paper["id"] + ".html")
            if (
                abstract_digest(page.read_text(encoding="utf-8"), paper["id"].startswith("arxiv-"))
                != paper["abstract_sha256"]
            ):
                raise ValueError(f"Check the abstract or publisher markup for {page.name}")
        print(f"Matched {len(briefs)} abstract digests.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--html", type=Path)
    args = cli.parse_args()
    connections.verify()
    verify(connections.load(connections.DATA / "paths.json.gz"), args.html)
