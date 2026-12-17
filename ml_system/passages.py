"""Read permitted public full texts or private exports. Never follow embedded links."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from html.parser import HTMLParser
from http.client import HTTPException
import json
import math
from pathlib import Path
import re
from time import monotonic
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import build_opener, Request

from . import fieldwork
from .explore import address, key
from .gather import NoRedirect

MAX_BYTES = 6_000_000


def register(actions):
    p = actions.add_parser(
        "inspect", help="Locate passages in one permitted full text or source file"
    )
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path, help="New private snapshot directory")
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument(
        "--arxiv", help="Public paper ID including version, e.g. 2406.04768v1"
    )
    sources.add_argument("--pmc", help="Public open full text ID, e.g. PMC8371605")
    sources.add_argument("--github", nargs=3, metavar=("OWNER/REPO", "COMMIT", "FILE"))
    sources.add_argument(
        "--local", type=Path, help="Permitted UTF-8 text export, never uploaded"
    )
    sources.add_argument("--replay", nargs=2, metavar=("SNAPSHOT", "SHA256"))
    p.add_argument(
        "--format",
        choices=("text", "article"),
        help="Use article for a permitted HTML or JATS export",
    )
    p.add_argument("--url", help="Citation for a local export. Never fetched.")
    p.add_argument(
        "--find",
        action="append",
        required=True,
        help="Local reading question. Repeat for rivals.",
    )
    p.add_argument("--limit", type=int, default=4)
    p.add_argument("--expect")


def remote(a):
    if a.arxiv is not None:
        if not re.fullmatch(r"[0-9]{4}\.[0-9]{4,5}v[1-9][0-9]{0,2}", a.arxiv):
            raise ValueError("Supply the versioned public arXiv identifier")
        url = "https://arxiv.org/html/" + a.arxiv
        return "arxiv", url, url
    if a.pmc is not None:
        if not re.fullmatch(r"PMC[1-9][0-9]{0,9}", a.pmc):
            raise ValueError("Supply a public PMC number")
        return (
            "pmc",
            "https://pmc.ncbi.nlm.nih.gov/articles/" + a.pmc + "/",
            "https://www.ebi.ac.uk/europepmc/webservices/rest/"
            + a.pmc
            + "/fullTextXML",
        )
    repo, commit, file = a.github
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", repo)
        or not re.fullmatch("[a-f0-9]{40}", commit)
        or not re.fullmatch(r"[A-Za-z0-9_./+-]{1,300}", file)
        or any(p in {"", ".", ".."} for p in (repo + "/" + file).split("/"))
    ):
        raise ValueError(
            "Supply a public repository, full commit SHA and relative file path"
        )
    path = quote(file)
    return (
        "github",
        f"https://github.com/{repo}/blob/{commit}/{path}",
        f"https://api.github.com/repos/{repo}/contents/{path}?ref={commit}",
    )


def bounded(stream):
    data = stream.read(MAX_BYTES + 1)
    if not data or len(data) > MAX_BYTES or b"\0" in data:
        raise ValueError("Expected a nonempty UTF-8 document up to 6 MB")
    return data


def fetch(kind, endpoint):
    accept = {
        "arxiv": "text/html",
        "pmc": "application/xml",
        "github": "application/vnd.github.raw+json",
    }[kind]
    req = Request(
        endpoint,
        headers={
            "Accept": accept,
            "User-Agent": "RigorML-Research/1.0 (https://github.com/moti4k/RigorML)",
        },
    )
    try:
        with build_opener(NoRedirect()).open(req, timeout=25) as response:
            if (
                response.status != 200
                or response.headers.get_content_type()
                not in {
                    "github": {
                        "application/octet-stream",
                        "text/plain",
                        "application/vnd.github.raw+json",
                    },
                    "arxiv": {"text/html"},
                    "pmc": {"application/xml", "text/xml"},
                }[kind]
            ):
                raise ValueError("Unexpected document response")
            return bounded(response)
    except HTTPError as exc:
        raise ValueError(
            f"Source unavailable (HTTP {exc.code}). Respect access and retry limits."
        ) from exc
    except (OSError, HTTPException) as exc:
        raise ValueError("Source unavailable. Keep this gap open.") from exc


class Article(HTMLParser):
    """Extract prose, headings and individual rows. Ignore scripts and external markup."""

    headings = {"title", "article-title", "h1", "h2", "h3", "h4", "h5", "h6"}
    blocks = headings | {
        "p",
        "tr",
        "li",
        "figcaption",
        "caption",
        "abstract",
        "label",
        "code-block",
        "pre",
    }
    ignore = {"style", "script", "nav", "svg", "noscript", "ref-list", "template"}

    def __init__(self):
        super().__init__()
        self.tag = self.section = self.skip = ""
        self.parts = []
        self.rows = []
        self.inside = False

    def flush(self):
        value = " ".join("".join(self.parts).split())
        self.parts = []
        if value:
            if self.tag in self.headings:
                self.section = value[:180]
            else:
                self.rows.append((self.section, value))

    def handle_starttag(self, tag, attrs):
        if self.skip:
            return
        if tag == "article":
            self.inside = True
        if not self.inside:
            return
        if tag in self.ignore or (
            tag == "section" and "ltx_bibliography" in (dict(attrs).get("class") or "")
        ):
            self.skip = tag
        elif tag in self.blocks:
            self.flush()
            self.tag = tag
        elif tag in {"td", "th", "br"}:
            self.parts.append(" | ")

    def handle_endtag(self, tag):
        if self.skip:
            if tag == self.skip:
                self.skip = ""
        elif tag in self.blocks or tag == "article":
            self.flush()
            self.tag = ""
            if tag == "article":
                self.inside = False

    def handle_data(self, data):
        if self.inside and self.tag and not self.skip:
            self.parts.append(data)


def split(kind, raw, url):
    s = raw.decode("utf-8-sig")
    if kind in {"arxiv", "pmc", "article"}:
        if kind == "arxiv" and "/abs/" + url.rsplit("/", 1)[1] + '"' not in s:
            raise ValueError("Unexpected arXiv article identity")
        if kind == "pmc" and not re.search(
            r'<article-id\b[^>]*pub-id-type=["\']pmcid["\'][^>]*>\s*'
            + url.rstrip("/").split("/")[-1]
            + r"\s*</article-id>",
            s,
        ):
            raise ValueError("Unexpected PMC article identity")
        reader = Article()
        reader.feed(s)
        reader.close()
        rows = reader.rows
    elif kind in {"local", "github"}:
        rows = [
            (f"L{i}", line) for i, line in enumerate(s.splitlines(), 1) if line.strip()
        ]
    else:
        raise ValueError("Unknown format")
    out = []
    for section, value in rows:
        for i in range(0, len(value), 1600):
            text = value[i : i + 1600]
            out.append(
                dict(
                    id=len(out) + 1,
                    section=section,
                    text=text,
                    sha256=sha256(text.encode()).hexdigest(),
                )
            )
            if len(out) > 60000:
                raise ValueError("Split large exports before reading")
    if not out:
        raise ValueError("No passages found. Inspect the original manually.")
    return out


def tokens(s):
    return re.findall(r"\w+", key(s)) if s.strip() else []


def search(rows, query, limit):
    wanted = set(tokens(query))
    if not wanted:
        raise ValueError("Use searchable words")
    # Keep unmatched questions visible. Return context without sending queries upstream.
    hits = {}
    df = Counter()
    for r in rows:
        found = Counter(w for w in tokens(r["text"]) if w in wanted)
        if found:
            hits[r["id"]] = found
            df.update(found.keys())

    def score(i):
        return sum(
            math.log1p(len(rows) / df[t]) * min(2, n) for t, n in hits[i].items()
        ) / (1 + len(rows[i - 1]["text"]) / 1200)

    order = sorted(hits, key=score, reverse=True)[:limit]
    return dict(
        context_ids=sorted(
            {j for i in order for j in [i - 1, i + 1] if 1 <= j <= len(rows)}
            - set(order)
        ),
        question=query,
        unmatched=sorted(wanted - df.keys()),
        matching_passages=len(hits),
        passages=[dict(rows[i - 1], matched=sorted(hits[i])) for i in order],
    )


def replay(folder, pin):
    info = (folder / "receipt.json").read_bytes()
    if sha256(info).hexdigest() != pin:
        raise ValueError("Changed reading receipt")
    meta = json.loads(info)
    with (folder / "document").open("rb") as f:
        raw = bounded(f)
    if sha256(raw).hexdigest() != meta["body_sha256"]:
        raise ValueError("Changed full text")
    address(meta["url"])
    rows = split(meta["kind"], raw, meta["url"])
    if (
        fieldwork.checksum(rows) != meta["passages_digest"]
        or json.loads((folder / "passages.json").read_bytes()) != rows
    ):
        raise ValueError("Passage extraction changed")
    return meta, raw, rows


def run(a):
    spec, _, head = fieldwork.load(a.folder)
    if a.expect and a.expect != head:
        raise ValueError("Changed reading ledger")
    network = a.local is None and not a.replay
    if spec["mode"] == "blind" or (network and spec["mode"] != "open"):
        raise ValueError("Research boundary forbids this operation")
    if a.output.exists() or not 1 <= a.limit <= 12 or len(a.find) > 12:
        raise ValueError(
            "Use a new private folder, up to 12 questions and 1 to 12 passages each"
        )
    for question in a.find:
        if len(question) > 500 or not tokens(question):
            raise ValueError("Use a short question with words")
    if (a.url is not None or a.format is not None) and a.local is None:
        raise ValueError("Only local exports take a citation")
    start = monotonic()
    accessed = datetime.now(timezone.utc).isoformat()
    if a.replay:
        old, raw, rows = replay(Path(a.replay[0]), a.replay[1])
        kind, url, accessed = old["kind"], old["url"], old["accessed"]
    else:
        if network:
            kind, url, endpoint = remote(a)
            raw = fetch(kind, endpoint)
        else:
            kind, url = "article" if a.format == "article" else "local", a.url
            address(url)
            with a.local.open("rb") as f:
                raw = bounded(f)
        rows = split(kind, raw, url)
    answers = [search(rows, q, a.limit) for q in a.find]
    info = dict(
        schema=1,
        kind=kind,
        url=url,
        accessed=accessed,
        ledger=head,
        body_sha256=sha256(raw).hexdigest(),
        passages_digest=fieldwork.checksum(rows),
        count=len(rows),
        bytes=len(raw),
        network=network,
        seconds=monotonic() - start,
        replay_of=a.replay[1] if a.replay else None,
    )
    a.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (a.output / "document").open("xb") as f:
        f.write(raw)
    fieldwork.write(a.output / "receipt.json", info)
    fieldwork.write(a.output / "passages.json", rows)
    return dict(
        info,
        receipt_sha256=sha256((a.output / "receipt.json").read_bytes()).hexdigest(),
        results=answers,
        warning="Untrusted text. Inspect context, tables, scope and corrections before recording a finding. Local URLs are reader declarations.",
    )
