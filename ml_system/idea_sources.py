"""Turn public references into testable, traceable leads. No remote lookup or code execution."""
from hashlib import sha256
from functools import lru_cache

from .campaign.effects import EFFECTS, checked_effects
from .campaign.notebooks import Catalog, link, paths
from .campaign.solutions import catalog
from .semantic_catalog import allowed_rows, exclusion_keys, _key


def ident(*args):
    return sha256(repr(args).encode()).hexdigest()[:20]


def author_weight(ranks):
    # A directly linked author's track is independent of the notebook's own results.
    return max([0.] + [cap*(251-r)/250 for t, cap in [("Competitions", .025), ("Scripts", .012)]
                       if (r := ranks.get(t)) and 1 <= r <= 250])


def prior(card):
    if card.get("caution") or card.get("kind") == "author-report":
        return 0.
    if card["kind"] == "notebook":
        return author_weight(card["author_ranks"])
    rank = card.get("placement")
    return .04*(11-rank)/10 if rank and 1 <= rank <= 10 else 0.


def report_sign(values):
    signs = set(values)
    return 1 if signs == {"better"} else -1 if signs == {"worse"} else 0


@lru_cache(maxsize=1)
def notebooks():
    return Catalog()


def programs(blocked):
    c = notebooks()
    for i, _ in c._cohort(range(len(c.rows)), None, blocked, None, 250, True):
        raw = c._get(i)
        copies = [raw["canonical"], *raw["matches"]]
        sources = [item for item in copies if item.get("version") and author_weight(item.get("ranks", {}))]
        if not sources or not raw["steps"]:
            continue
        if blocked:
            ids = [raw["id"], raw["code_sha256"]]
            for s in copies:
                ids.extend([s.get("sha256", ""), str(s.get("version", "")), link(s), *s.get("contests", [])])
            if set(blocked).intersection(map(_key, ids)):
                continue
        src = max(sources, key=lambda x: author_weight(x["ranks"]))
        # An edge is an observed relation. Co-occurring calls alone imply no direction.
        steps = list(dict.fromkeys(s[0] for s in raw["steps"]))
        pairs = list(dict.fromkeys(sig for sig, _ in paths(raw, 2)))
        signature = "/".join([pairs[0][0], pairs[0][2]] if pairs else steps[:2])
        yield dict(id="notebook:"+raw["id"], kind="notebook", method=signature, title=" · ".join(src["contests"]) or "Public notebook",
                   text=", ".join(steps[:30]), stage=steps[0].split(":")[0], terms=" ".join(steps),
                   source=link(src), author_ranks=src["ranks"], normalized_sha256=raw["code_sha256"],
                   source_sha256=src["sha256"], relations=pairs[:4], family=(src["contests"] or [raw["id"]])[0],
                   test="Check input availability at each call. Reproduce one operation on a matched split.",
                   scope="Static calls. The ranks belong to the author. Placement and effect are unknown.")


def records(exclude=(), *, historical_competitions=False):
    keys = exclusion_keys(exclude)
    blocked = set(keys)
    for r in allowed_rows(keys):
        # Repeated lag and ablation contrasts share fits. They belong in the
        # evidence graph, not in the queue as independent proposals.
        if r.get("comparison_group"):
            continue
        # Author comparisons have their own normalized representation below.
        if r["id"].startswith("claim:"):
            continue
        category = {"observed":"measurement", "paper":"paper"}.get(r["id"].partition(":")[0], "reviewed")
        yield dict(id=r["id"], kind=category, method=r["method"], title=r["title"],
                   text=r["mechanism"], test=r["experiment"], terms=r["terms"],
                   family=(r["provenance"] or [r["source"]])[0], stage=r["id"].partition(":")[0],
                   source=r["source"], scope=r["scope"], requires=r["requires"],
                   conflicts=r["conflicts"], decision=r["decision"], references=r.get("sources", []),
                   caution=r["decision"] in ("failed_transfer_gate", "negative", "no_trade", "no_gain", "unconfirmed_transfer"))
    rows, rules, _ = catalog(historical=historical_competitions)
    reports = checked_effects(EFFECTS) if historical_competitions else checked_effects()
    cautions = set()
    for r in reports:
        if blocked.intersection(map(_key, [r["contest"], r["url"], r["span_sha256"]])):
            continue
        effect = report_sign(r["outcomes"].values())
        if effect <= 0:
            cautions.add((r["url"], r["method"].partition(":")[-1]))
        yield dict(id="report:"+ident(r["url"], r["change"], r["lines"]), kind="author-report",
                   method=r["method"], title=r["change"], family=r["contest"], source=r["url"],
                   stage=r["method"].partition(":")[0], text="Compared with "+r["control"],
                   terms=r["contest"], placement=r["rank"], outcomes=r["outcomes"], report_sign=effect,
                   scope="First-person comparison in its reported setting.", test=r["scope"],
                   locator=[r["lines"], r["span_sha256"]], caution=effect < 0)
    for r in rows:
        kind = r["kind"]
        if kind == "directory" or blocked.intersection(map(_key, [r["contest"], r["url"]])):
            continue
        for method in r["methods"]:
            if kind == "primary":
                line, hashed, warning = r["methods"][method]
                warning |= (r["url"], method) in cautions
                desc = f"Discussion mentions {method}."
            else:
                line, hashed, warning = r["line"], r["sha256"], False
                desc = " → ".join(r["path"])
            if _key(hashed) in blocked:
                continue
            rule = rules[method]
            yield dict(id="solution:"+ident(r["url"], r["contest"], method, line, r["rank"]),
                       kind="mention" if kind == "primary" else "organizer", method=method,
                       title=r["title"], text=desc, terms=r["contest"]+" "+r.get("tags", ""),
                       family=r["contest"], stage=rule["stage"], source=r["url"], placement=r["rank"],
                       locator=[line, hashed], test=r.get("test", rule["test"]), caution=bool(warning),
                       scope="Check the surrounding passage for rejection or caveats." if warning else
                       "Placement belongs to the whole solution. This operation has no isolated score here.")
    yield from programs(keys)
