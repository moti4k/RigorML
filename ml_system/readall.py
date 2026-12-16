"""Offer every permitted method to a reader. No similarity gate or automatic execution."""
import argparse
import json
from pathlib import Path
import random
import re

from .lab_agents import codex, digest
from .semantic import _index
from .semantic_catalog import exclusion_keys

INSTRUCTION = (
    "Review ALL numbered method cards. Columns are number, title, mechanism, experiment, requirements, "
    "conflicts. For each query independently select up to five directly relevant methods. Compare the "
    "mechanism and assumptions, including analogies across domains. Do not select generic methods just "
    "because a word matches. Abstain when none apply. Output only comma-separated card numbers, best "
    "first, or '-' for abstention. Queries can have different languages. Do not give explanations."
)


def inventory(exclude=(), seed=113, *, archive=False):
    index = _index(exclusion_keys(exclude), archive=archive)
    rows = list(index[0]) if index else []
    random.Random(seed).shuffle(rows)
    return rows


def packet(queries, rows, seed):
    if not queries or not all(isinstance(q, str) and q.strip() for q in queries):
        raise ValueError("Provide nonempty queries")
    positions = list(range(len(queries)))
    random.Random(seed+1).shuffle(positions)
    cards = [[i, r["title"], r["mechanism"], r["experiment"], r["requires"], r["conflicts"]]
             for i, r in enumerate(rows, 1)]
    if any(r["id"].startswith(("observed:", "claim:", "paper:")) for r in rows):
        for card, r in zip(cards, rows):
            card.append(r["scope"])
    return dict(cards=cards, queries={f"item{j}": queries[pos] for j, pos in enumerate(positions)}), positions


def decode(answer, rows, positions):
    if set(answer) != {f"item{j}" for j in range(len(positions))}:
        raise ValueError("Incomplete ballot")
    choices = [None] * len(positions)
    for j, pos in enumerate(positions):
        value = answer[f"item{j}"].strip()
        if value == "-":
            choices[pos] = []
            continue
        if not re.fullmatch(r"[1-9][0-9]*(?:\s*,\s*[1-9][0-9]*){0,4}", value):
            raise ValueError("Invalid card numbers")
        ids = list(map(int, value.split(",")))
        if len(set(ids)) != len(ids) or max(ids) > len(rows):
            raise ValueError("Unknown or repeated card")
        choices[pos] = [rows[i-1]["id"] for i in ids]
    return choices


def review(queries, *, exclude=(), seed=113, model=None, reader=codex, rows=None):
    if rows is None:
        rows = inventory(exclude, seed)
    elif exclude:
        raise ValueError("Filter the entire inventory before constructing a subset")
    request, order = packet(queries, rows, seed)
    if not rows:
        raise ValueError("No permitted cards")
    prompt = INSTRUCTION
    if len(request["cards"][0]) == 7:
        prompt += " The final column gives limitations. A claimed result or a failure can suggest a test, not a recommendation."
    answer, audit = reader(request, prompt, list(request["queries"]), model=model, timeout=900)
    return dict(seed=seed, inventory=digest([r["id"] for r in rows]), count=len(rows),
                packet=digest(request), choices=decode(answer, rows, order), audit=audit)


def outline(query, rows, seed):
    """Expose the breadth of eligible mechanisms without a similarity cutoff."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Provide a nonempty query")
    return dict(
        query=query,
        seed=seed,
        snapshot=digest([query, seed, rows]),
        instruction=(
            "Scan all titles and constraints. Choose any numbers for closer reading, including "
            "distant analogies. Widen the search if useful. You may also propose a new mechanism."
        ),
        columns=["number", "title", "requires", "conflicts"],
        cards=[[i, r["title"], r["requires"], r["conflicts"]] for i, r in enumerate(rows, 1)],
    )


def focus(query, rows, seed, saved, numbers):
    # Rebuild from permitted local cards. A saved outline cannot add cards to the input.
    if saved != outline(query, rows, seed):
        raise ValueError("Query, seed, eligible inventory or outline changed. Export a fresh outline.")
    if not numbers or any(type(i) is not int or i < 1 or i > len(rows) for i in numbers):
        raise ValueError("Choose valid one-based card numbers")
    if len(set(numbers)) != len(numbers):
        raise ValueError("Repeated card number")
    return [rows[i - 1] for i in numbers]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--seed", type=int, default=113)
    parser.add_argument("--codex", action="store_true", help="Send query and all permitted cards to the configured Codex CLI")
    parser.add_argument("--model")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--outline", action="store_true", help="Export all eligible titles and constraints locally")
    mode.add_argument("--focus-from", type=Path, help="Expand a selection from a saved outline")
    parser.add_argument("--pick", nargs="+", type=int, help="One-based numbers from the outline")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Use a new output file")
    rows = inventory(args.exclude, args.seed)
    if bool(args.pick) != bool(args.focus_from):
        parser.error("Use --focus-from and --pick together")
    if args.outline and args.codex:
        parser.error("Outline export is local. Use --codex only for the full or focused review.")
    if args.focus_from:
        saved = json.loads(args.focus_from.read_bytes())
        rows = focus(args.query, rows, args.seed, saved, args.pick)
    if args.outline:
        result = outline(args.query, rows, args.seed)
    elif args.codex:
        result = review([args.query], rows=rows, seed=args.seed, model=args.model)
        lookup = {r["id"]: r for r in rows}
        result["cards"] = [lookup[k] for k in result["choices"][0]]
    else:
        request, _ = packet([args.query], rows, args.seed)
        result = dict(instruction=INSTRUCTION, request=request, key=[r["id"] for r in rows])
    if args.focus_from:
        result["focus"] = dict(snapshot=saved["snapshot"], outline_numbers=args.pick, eligible=len(saved["cards"]))
    content = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            print(content, file=f)
    else:
        print(content)


if __name__ == "__main__":
    main()
