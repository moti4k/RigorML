"""Read paired research evidence, audit page locators and turn a claim into a falsifiable trial."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import unicodedata

CATALOG = Path(__file__).with_name("papers.json")
TEXT = ("title", "scope", "reported", "limit", "test", "topic")
DECISIONS = ("observation", "control", "candidate", "evaluation_unit", "availability",
             "metric", "budget", "failure_condition", "independent_check")


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def load(path=CATALOG):
    items = json.loads(path.read_bytes())
    if not isinstance(items, list) or not items:
        raise ValueError("Provide a nonempty array of papers")
    result = {}
    for item in items:
        key = item["id"]
        if not re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}", key) or key in result:
            raise ValueError(f"Bad or duplicate arXiv identifier: {key}")
        if not re.fullmatch(r"[a-f0-9]{64}", item["sha256"]):
            raise ValueError("Missing or invalid file digest")
        if any(not isinstance(item.get(k), str) or not item[k].strip() for k in TEXT):
            raise ValueError(f"Incomplete claim or transfer analysis: {key}")
        anchors = item["anchors"]
        if len(anchors) < 2 or any(type(a["page"]) is not int or a["page"] <= 0
                                   or len(normalize(a["find"])) < 7 for a in anchors):
            raise ValueError("Provide at least two page-level locators")
        if len({normalize(a["find"]) for a in anchors}) < 2:
            raise ValueError("A repeated locator supplies no second check")
        result[key] = item
    for key, card in result.items():
        if card["read_with"] not in result or key == card["read_with"]:
            raise ValueError(f"Invalid paired reading for {key}")
    return result


def verify_pages(card, pages):
    for anchor in card["anchors"]:
        i = anchor["page"]-1
        if not 0 <= i < len(pages) or normalize(anchor["find"]) not in normalize(pages[i]):
            raise ValueError(f"Missing locator in {card['id']} on PDF page {i+1}")


def verify_pdf(card, folder):
    path = (folder / (card["id"]+".pdf")).resolve()
    if sha256(path.read_bytes()).hexdigest() != card["sha256"]:
        raise ValueError(f"Different PDF revision: {card['id']}")
    result = subprocess.run(["pdftotext", "-layout", str(path), "-"], stdout=subprocess.PIPE,
                            check=True, timeout=60)
    verify_pages(card, result.stdout.decode("utf8").split("\f"))


def readings(cards, topic):
    if topic is None:
        return cards
    keys = [k for k, c in cards.items() if topic in (c["topic"], k)]
    if not keys:
        raise ValueError("Choose an id or topic: " + ", ".join(sorted({c["topic"] for c in cards.values()})))
    return {k:cards[k] for k in keys + [cards[k]["read_with"] for k in keys]}


def register(cards, key, spec, out):
    if key not in cards:
        raise ValueError("Specify a single source id")
    item = cards[key]
    if set(spec) != set(DECISIONS) or any(not isinstance(x,str) or not x.strip() for x in spec.values()):
        raise ValueError("Fill exactly these fields: " + ", ".join(DECISIONS))
    if normalize(spec["control"]) == normalize(spec["candidate"]):
        raise ValueError("A matched comparison needs two distinct recipes")
    record = dict(primary=item, paired=cards[item["read_with"]], proposed=spec, status="unmeasured")
    encoded = (json.dumps(record, sort_keys=True, ensure_ascii=False, indent=2)+"\n").encode()
    with out.open("xb") as f:
        f.write(encoded)
    return sha256(encoded).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topic", nargs="?", help="Topic or arXiv id. Includes the accompanying reading.")
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--pdf-dir", type=Path, help="Verify trusted PDFs named ID.pdf with pdftotext")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--register", type=Path, help="Local trial JSON with " + ", ".join(DECISIONS))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        cards = load(args.catalog)
        subset = readings(cards, args.topic)
        if args.pdf_dir:
            for card in subset.values():
                verify_pdf(card, args.pdf_dir)
        if args.register or args.out:
            if not (args.register and args.out):
                parser.error("--register needs --out")
            print(register(cards, args.topic, json.loads(args.register.read_text()), args.out))
        elif args.audit:
            print(json.dumps(dict(papers=len(subset), topics=sorted({c["topic"] for c in subset.values()}),
                                  checked_pdfs=len(subset) if args.pdf_dir else 0,
                                  checked_locators=sum(len(c["anchors"]) for c in subset.values()) if args.pdf_dir else 0)))
        elif args.json:
            print(json.dumps(list(subset.values()), indent=2, ensure_ascii=False))
        else:
            for key, card in subset.items():
                print(f"\n{key}  {card['title']}  [{card['topic']}]")
                print(f"https://arxiv.org/abs/{key}  ·  Pair with {card['read_with']}")
                print("  ".join(f"p. {a['page']}  {a['find']}" for a in card["anchors"]))
                for field in ("scope", "reported", "limit", "test"):
                    print(f"{field.title():10} {card[field]}")
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
