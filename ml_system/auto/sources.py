"""Local acquisition review. Column hints never grant rights or certify availability."""

import csv
import gzip
import bz2
import lzma
import json
import re
from pathlib import Path


# Resolve common spellings only. Ambiguous source semantics belong in the explicit inventory.
FIELDS = {
    "clock": [("received_at", "receipt_ms", "local_timestamp", "ingested_at", "available_at")],
    "vintage": [("vintage", "released_at", "revision_id", "published_at")],
    "book": [
        ("bid", "best_bid", "bids_0_price"),
        ("ask", "best_ask", "asks_0_price"),
        ("bid_size", "bid_qty", "bids_0_amount"),
        ("ask_size", "ask_qty", "asks_0_amount"),
    ],
    "depth": [("bid_five", "bids_4_amount"), ("ask_five", "asks_4_amount")],
    "tape": [
        ("trade_id", "agg_trade_id"),
        ("trade_price", "price"),
        ("trade_size", "qty", "quantity"),
    ],
    "fills": [("order_id", "client_order_id"), ("filled_qty", "fill_qty"), ("ack_at", "ack_ms")],
    "peer": [("peer_quote", "peer_value", "peer_price", "peer_return", "peer_mid")],
    "posts": [("tweet_id", "post_id"), ("posted_at", "published_at", "created_at")],
    "weather": [("weather", "temp", "temperature", "wind_speed", "wspm")],
    "chain": [("block_height", "block_hash", "txcnt", "adractcnt", "blkcnt")],
    "entity": [("entity_id", "patient_id", "subject_id", "speaker_id", "author_id", "group_id")],
    "origin": [("source_id", "site_id", "device_id", "camera_id", "document_id", "publisher_id")],
    "labels": [("annotator_id", "rater_id", "label_version", "reviewer_id")],
    "exposure": [("impression_id", "exposure_id"), ("propensity", "display_probability")],
    "calendar": [("holiday", "promotion", "is_holiday", "planned_event")],
    "resolution": [("market_id", "condition_id"), ("resolution_rule", "resolution_source")],
}

# Source -> mechanism, concrete smallest useful sample, negative control.
CATALOG = {
    "clock": (
        "Separate information delay from model error",
        "Instrument the local receiver. Keep event, receipt, decision, sequence and outage records.",
        "Delay receipt times. Compare stale values and the actual no-data fallback.",
    ),
    "vintage": (
        "Separate publication time from revisions",
        "Collect original releases with valid time, publication time and revision ID.",
        "Freeze the first available release and compare with a deliberately delayed version.",
    ),
    "book": (
        "Separate the cost of crossing from directional information",
        "Collect synchronized best quotes and sizes, instrument, sequence and fee schedule.",
        "Compare no action, a spread-only rule and delayed quotes after costs.",
    ),
    "depth": (
        "Measure liquidity beyond the touch",
        "Capture sequenced snapshots and deltas through thin and deep periods.",
        "Keep spread and best sizes. Remove deeper levels and check gaps in the sequence.",
    ),
    "tape": (
        "Distinguish traded volume from cancellations",
        "Match timestamped prints, sizes, deduplication IDs and aggressor convention to valid book segments.",
        "Shift the tape within sessions. Do not equate trades at a price with actual fills.",
    ),
    "fills": (
        "Identify queue outcomes and adverse selection",
        "Use permitted historical own order acknowledgements, partial fills, cancels and rejects, including unfilled orders.",
        "Compare observed fill rates and post-fill markouts to a depth proxy at equal latency.",
    ),
    "peer": (
        "Test whether a related series leads the local process",
        "Request a synchronized sample from a related site or second venue, including outages, symbol mapping and receipt times.",
        "Compare own history, availability only, true peer and a deliberately stale peer.",
    ),
    "posts": (
        "Test whether public event information arrives before the decision",
        "Use a permitted X or news sample with first observation, publication time, revisions and coverage. Include quiet windows.",
        "Match event intensity with a count-only control. Deduplicate reposts and delay receipt. Exclude later engagement.",
    ),
    "weather": (
        "Distinguish shared weather from an intrinsic cycle",
        "Obtain location-matched observations or archived forecasts with issue and valid times.",
        "Compare a seasonal baseline, issued forecast and stale forecast. Exclude future realized weather.",
    ),
    "chain": (
        "Test state changes visible by the decision clock",
        "Collect public block IDs, observed times, commitment status and corrections for the same instruments.",
        "Delay finality and remove orphaned history using only facts known at the time.",
    ),
    "entity": (
        "Measure dependence from repeated entities",
        "Request stable pseudonymous group keys and sampling policy for a small consented extract.",
        "Hold out whole entities. Keep identifiers out of the model.",
    ),
    "origin": (
        "Test whether a collection process is a hidden shortcut",
        "Retain site, device, capture batch or document lineage across the target population.",
        "Compare within-origin results to unseen origins and test a metadata-only baseline.",
    ),
    "labels": (
        "Distinguish label noise from a representational failure",
        "Blindly adjudicate matched difficult and random examples with a second reviewer.",
        "Compare with equal-cost random relabeling. Keep evaluation labels unchanged.",
    ),
    "exposure": (
        "Separate ranking quality from what was shown",
        "Record full eligible sets, displayed positions and logged probabilities including nonclicks.",
        "Check overlap and compare retrieval recall and reranking on complete queries.",
    ),
    "calendar": (
        "Test known changes in demand or operating hours",
        "Request schedules as announced, including cancellation times and normal periods.",
        "Compare ex-ante calendars against shifted dates and calendar-only controls.",
    ),
    "resolution": (
        "Check outcome definition and censoring in prediction markets",
        "Keep rule versions, eligibility windows, voids, disputes and resolution times.",
        "Hold out whole events and report unresolved outcomes separately.",
    ),
}

# Operational records, identifiers and outcome provenance are audit controls.
AUDIT_ONLY = frozenset(
    {"clock", "vintage", "entity", "labels", "origin", "fills", "exposure", "resolution"}
)

PROFILES = {
    "general": ["entity", "origin", "labels"],
    "series": ["clock", "vintage", "peer", "calendar"],
    "vision": ["entity", "origin", "labels"],
    "text": ["origin", "entity", "labels", "vintage"],
    "retrieval": ["exposure", "entity", "labels"],
    "market": ["clock", "book", "tape", "depth", "peer", "fills"],
}
ALIASES = {
    "table": "general",
    "image": "vision",
    "ranking": "retrieval",
    "forecast": "series",
    "waveform": "series",
}


def names(path):
    if path is None:
        return None
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        return pq.ParquetFile(path).schema_arrow.names
    opener = {".gz": gzip.open, ".bz2": bz2.open, ".xz": lzma.open}.get(path.suffix.lower(), open)
    with opener(path, "rt", encoding="utf-8-sig", newline="") as src:
        header = next(csv.reader(src), None)
    if not header:
        raise ValueError("Missing header")
    return header


def catalog(card):
    more = card.get("extra_sources", {})
    if not isinstance(more, dict):
        raise ValueError("Provide extra_sources by role")
    out = CATALOG.copy()
    for role, rec in more.items():
        fields = ("mechanism", "sample", "control")
        if (
            not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", role)
            or role in out
            or not isinstance(rec, dict)
            or set(rec) != set(fields)
            or any(not isinstance(v, str) or not v.strip() for v in rec.values())
        ):
            raise ValueError("Use a new role and state its mechanism, sample and control")
        out[role] = tuple(rec[k] for k in fields)
    return out


def inventory(card, columns):
    roles = catalog(card)
    stock = card.get("source_inventory", {})
    if not isinstance(stock, dict) or set(stock) - roles.keys():
        raise ValueError("Declare source_inventory by supported role")

    def normalize(s):
        return re.sub("[^a-z0-9]+", "_", s.lower()).strip("_")

    excluded = card.get("contract", {}).get("target")
    actual = set(columns if columns is not None else []) - {excluded}
    if columns is not None and (len(columns) != len(set(columns)) or "" in columns):
        raise ValueError("Provide unique, nonempty columns")
    observed = {normalize(s) for s in actual}
    out = {}
    for role in roles:
        pattern = FIELDS.get(role, [])
        rec = stock.get(role, {})
        if not isinstance(rec, dict) or set(rec) - {"columns", "rights", "clock", "basis", "cost"}:
            raise ValueError("Review source fields, rights, clock, basis and cost")
        cols = rec.get("columns", [])
        if (
            not isinstance(cols, list)
            or not all(isinstance(c, str) and c.strip() for c in cols)
            or len(set(cols)) != len(cols)
            or excluded in cols
        ):
            raise ValueError("Use source field names only, never the target")
        rights = rec.get("rights", "unknown")
        timing = rec.get("clock", "unknown")
        basis = rec.get("basis")
        cost = rec.get("cost")
        if rights not in ("unknown", "permitted", "denied") or timing not in (
            "unknown",
            "on_time",
            "scenario",
            "late",
        ):
            raise ValueError("Review source rights and timing")
        if (rights == "permitted" or timing == "on_time") and (
            not isinstance(basis, str) or not basis.strip()
        ):
            raise ValueError(
                "Record a provenance or agreement reference and clock evidence in basis"
            )
        if cost is not None and (type(cost) not in (int, float) or not 0 <= cost < float("inf")):
            raise ValueError("Expected a finite nonnegative pilot cost")
        if cols:
            present = (
                "declared"
                if columns is None
                else ("mapped" if set(cols) <= actual else "incomplete")
            )
        elif columns is None:
            present = "unknown"
        else:
            hits = sum(bool(set(group) & observed) for group in pattern)
            present = (
                "hint" if pattern and hits == len(pattern) else ("partial" if hits else "unmapped")
            )
        out[role] = dict(match=present, rights=rights, clock=timing, cost=cost)
    return out


def plan(card, columns=None, *, mode="offline", error=None):
    if mode not in ("offline", "open", "blind"):
        raise ValueError("Unknown evidence boundary")
    if (
        not isinstance(card, dict)
        or not isinstance(card.get("domain"), str)
        or not card["domain"].strip()
    ):
        raise ValueError("Provide the task domain")
    domain = ALIASES.get(card.get("domain"), card.get("domain", "general"))
    profile = PROFILES.get(domain, PROFILES["general"])
    roles = catalog(card)
    stock = inventory(card, columns)
    focus = card.get("source_tests", [])
    if not isinstance(focus, list) or any(not isinstance(k, str) or k not in roles for k in focus):
        raise ValueError("Use supported roles in source_tests")
    topics = " ".join(str(card.get(k, "")) for k in ("goal", "unit", "known_at")).casefold()
    extras = []
    for role, strings in [
        (
            "weather",
            ("temperature", "weather", "pollution", "solar", "wind power", "погод", "загрязнен"),
        ),
        (
            "posts",
            ("twitter", "news", "posts", "social", "event", "crypto", "твит", "крипт", "новост"),
        ),
        ("chain", ("on-chain", "blockchain", "crypto", "крипт", "solana", "блокчейн")),
        ("resolution", ("polymarket", "kalshi", "prediction market", "рынок прогноз")),
    ]:
        if any(s in topics for s in strings):
            extras.append(role)
    signals = []
    reactive = []
    if error:
        if error.get("partition") != "development":
            raise ValueError("Use development feedback only")
        if error["loss_share"] > 0.5:
            signals.append("Most development loss comes from the worst tenth of units")
            reactive.append("fills" if domain == "market" else "labels")
        if error.get("missing"):
            signals.append("Loss is elevated on incomplete rows")
            reactive.append("clock" if domain in ("series", "market") else "origin")
        if error.get("late_decay"):
            signals.append("The final development period deteriorated")
            reactive.extend(["clock", "peer"])
    if domain == "market":
        extras.append("posts")
    # Keep novel sources outside the fixed examples available as an explicit research prompt.
    order = list(
        dict.fromkeys(
            [
                *reactive,
                *focus,
                *card.get("extra_sources", {}),
                *profile,
                *extras,
                *card.get("source_inventory", {}),
            ]
        )
    )
    if mode == "blind":
        order = [
            k
            for k in order
            if k in focus
            or k in card.get("source_inventory", {})
            or stock[k]["match"] in ("hint", "partial")
        ]
    proposals = []
    for role in order:
        row = stock[role]
        mechanism, sample, control = roles[role]
        if row["rights"] == "denied":
            action = "exclude"
        elif role in AUDIT_ONLY and row["match"] == "mapped" and row["rights"] == "permitted":
            action = "audit_only"
        elif row["clock"] == "late":
            action = "delay_or_exclude"
        elif (
            row["match"] == "mapped"
            and row["rights"] == "permitted"
            and row["clock"] == "on_time"
            and not row["cost"]
        ):
            action = "local_ablation"
        elif (
            row["match"] == "mapped"
            and row["rights"] == "permitted"
            and row["clock"] == "scenario"
            and not row["cost"]
        ):
            action = "simulation_only"
        elif row["cost"] and mode != "blind":
            action = "request_approval"
        elif row["match"] in ("declared", "mapped", "hint", "partial", "incomplete"):
            action = "verify_existing"
        elif mode == "blind":
            action = "out_of_scope"
        else:
            action = "investigate" if mode == "open" else "check_local"
        proposals.append(
            dict(
                role=role,
                **row,
                action=action,
                mechanism=mechanism,
                sample=sample if action not in ("exclude", "out_of_scope") else None,
                control=control,
                requires_cost_approval=bool(row["cost"]),
            )
        )
    hypothesis = None
    possible = [
        r for r in proposals if r["action"] not in ("exclude", "out_of_scope", "delay_or_exclude")
    ]
    if possible and mode != "blind":
        item = possible[0]
        hypothesis = dict(
            role=item["role"],
            trigger=signals or ["Unverified transfer assumption"],
            test=(
                ""
                if item["role"] in AUDIT_ONLY
                else "Compare on identical units including missing records. "
            )
            + item["control"],
            reject="Stop if the gain disappears with the real release delay, on new groups, or under the agreed cost ceiling.",
        )
    follow_up = None
    if mode != "blind" and possible:
        follow_up = dict(
            question="Which unobserved variable could explain both the largest errors and the collection process?",
            alternatives=[
                "Find a proxy in existing inputs first.",
                "Identify an independent measurement with a different failure mode.",
                "Challenge the explanation with a shifted, missingness-only or matched control.",
            ],
            public_search="Use a scrubbed domain term and the measurement name to find the original provider, data dictionary, point-in-time archive, coverage gaps and licensing terms.",
            deliver="State what is available, what remains unknown, the smallest useful sample, expected change, cost and a reason to decline it.",
        )
    return dict(
        follow_up=follow_up,
        boundary=mode,
        signals=signals,
        proposals=proposals,
        hypothesis=hypothesis,
        advice_only=True,
        permissions="Confirm provenance, coverage, first observation, allowed training and retention. Ask before any purchase, terms acceptance or disclosure.",
        caveat="A name match is only a hint. Unmapped fields may exist under other names. Verify declarations against the upstream source.",
    )


def bind(cmds):
    p = cmds.add_parser(
        "sources", help="Review a task card and optional local header without opening target rows"
    )
    p.add_argument("card", type=Path)
    p.add_argument("--input", type=Path, help="Local CSV or Parquet")
    p.add_argument(
        "--public-query",
        help="Send only these explicit public dataset title terms to DataCite in open mode",
    )
    p.add_argument("--mode", choices=("open", "offline", "blind"), default="offline")


def main(a):
    card = json.loads(a.card.read_bytes())
    review = plan(card, names(a.input), mode=a.mode)
    if a.public_query is not None:
        if a.mode != "open":
            raise ValueError("External dataset search requires open mode")
        from .datasets import lookup

        review["datasets"] = lookup(a.public_query)
    print(json.dumps(review, ensure_ascii=False, indent=2, allow_nan=False))
