"""An exchange for original predictions and local experiments with a separate evaluator."""

from hashlib import sha256
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..arena.bundle import contract, implementation
from ..arena.discovery import value, masked
from ..arena.models import evaluate
from ..deep_eda.checks import interval, lower_gain
from ..deep_eda.design import Design
from ..deep_eda.encoding import relative_gain
from . import mechanisms
from .seal import encode, load, publish, save, sha


def read_table(path, precision):
    if precision not in ("default", "round_trip"):
        raise ValueError("Choose default or round_trip for CSV precision")
    return pd.read_csv(path, float_precision=None if precision == "default" else precision)


def table_receipt(path, precision="round_trip"):
    """Pin input bytes and how this host interprets the table. No raw fields in output."""
    original = sha(path)
    frame = read_table(path, precision)
    schema = [(name, str(dtype)) for name, dtype in frame.dtypes.items()]
    digest = sha256(encode(schema))
    for _, column in frame.items():
        digest.update(column.isna().to_numpy(dtype="u1").tobytes())
        if column.dtype.kind in "biuf":
            values = column.to_numpy()
            digest.update(values.astype(values.dtype.newbyteorder("<"), copy=False).tobytes())
        else:
            for value in column:
                if pd.isna(value):
                    continue
                raw = str(value).encode("utf-8")
                digest.update(len(raw).to_bytes(8, "little"))
                digest.update(raw)
    if sha(path) != original:
        raise ValueError("Changed source while reading table")
    return frame, dict(file=original, parsed=digest.hexdigest(), precision=precision,
                       rows=len(frame), columns=len(frame.columns), schema="rigorml.csv/1")


def design(data, card):
    if not isinstance(card.get("family"), str) or not card["family"].strip():
        raise ValueError("Provide a family for transfer exclusions")
    if not isinstance(card.get("domain"), str) or not card["domain"].strip() or card["domain"] == "market":
        raise ValueError("Provide a task domain. Market actions use the cost-aware project evaluator.")
    if card.get("purpose", "production") not in ("competition", "contest", "research", "production"):
        raise ValueError("Choose competition, research or production")
    if (
        type(card["seconds"]) not in (int, float)
        or not 0 < card["seconds"] < float("inf")
        or type(card["trials"]) is not int
        or card["trials"] < 1
    ):
        raise ValueError("Specify finite positive seconds and number of submitted forecasts")
    for key in ("exclude", "available", "unavailable"):
        values = card.get(key, [])
        if not isinstance(values, list) or not all(isinstance(v, str) and v.strip() for v in values):
            raise ValueError(f"{key} must list non-empty strings")
    if set(card.get("available", [])) & set(card.get("unavailable", [])):
        raise ValueError("Contradictory capabilities")
    spec = contract(card)
    if card["domain"] == "ranking" and spec.split != "group":
        raise ValueError("Require complete groups for ranking")
    if card["domain"] == "forecast" and spec.split != "time":
        raise ValueError("Require time for forecasting")
    if "csv_receipt" in card:
        expected = card["csv_receipt"]
        if not isinstance(expected, dict):
            raise ValueError("Supply the receipt from auto open inspect")
        frame, actual = table_receipt(data, expected["precision"])
        if actual != expected:
            raise ValueError("Input bytes or parsed table changed. Check the original file and parser.")
    else:
        frame = pd.read_csv(data)
    return Design(frame, spec)


def sources():
    return dict(
        **implementation(),
        exchange=sha(Path(__file__)),
        mechanisms=sha(Path(mechanisms.__file__)),
        seal=sha(Path(__file__).with_name("seal.py")),
    )


def tokens(d):
    # No target, score or phase in the public token.
    key = sha256(d.signature.astype("<u8").tobytes() + d.units.astype("<i8").tobytes()).hexdigest()
    return [sha256(f"{key}/{i}".encode()).hexdigest() for i in np.r_[d.check, d.audit]]


def fields(d):
    return ["prediction"] if d.width == 1 else [f"p{i}" for i in range(d.width)]


def export(root, data, card):
    """Provide fit labels and a single unlabeled query. Source data stays with the evaluator."""
    digest = sha(data)
    d = design(data, card)
    if "token" in d.x:
        raise ValueError("Reserve token for alignment")
    x = d.x.copy()
    if any(k in x or k == d.spec.target for k in ("__unit", "__series")) or d.spec.target == "token":
        raise ValueError("Reserve token, __unit and __series for the exchange")
    if d.spec.group or d.timed:
        x["__unit"] = d.units
    if d.spec.series:
        x["__series"] = d.series
    fit = x.iloc[d.search].copy()
    fit[d.spec.target] = d.target.iloc[d.search]
    query = x.iloc[np.r_[d.check, d.audit]].copy()
    query.insert(0, "token", tokens(d))
    if digest != sha(data):
        raise ValueError("Changed source")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    csv_options = {"lineterminator": "\n"} if "csv_receipt" in card else {}
    fit.to_csv(root / "fit.csv", index=False, mode="x", **csv_options)
    query.to_csv(root / "query.csv", index=False, mode="x", **csv_options)
    return save(
        root / "schema.json",
        dict(
            **({"csv_precision": card["csv_receipt"]["precision"]} if "csv_receipt" in card else {}),
            target=d.spec.target,
            metric=card["contract"]["metric"],
            labels=d.labels.tolist() if d.width > 1 else None,
            columns=["token", *fields(d)],
            split=d.spec.split,
            gap=d.spec.gap,
            fit=sha(root / "fit.csv"),
            query=sha(root / "query.csv"),
            warning="Use unit and series only as split keys. Do not fit on the query or future rows.",
        ),
    )


def predictions(csv, ids, columns):
    data = pd.read_csv(csv, dtype={"token": str}, float_precision="round_trip")
    if list(data) != columns or not data.token.is_unique or set(data.token) != set(ids):
        raise ValueError("Expected one forecast for every query token and no extra columns")
    p = data.set_index("token").loc[ids].to_numpy(dtype=float)
    if (
        not np.isfinite(p).all()
        or np.max(np.abs(p)) > 1e100
        or (
            len(columns) > 2 and (p.min() < 0 or p.max() > 1 or not np.allclose(p.sum(1), 1.0, atol=1e-7, rtol=0))
        )
    ):
        raise ValueError("Invalid prediction or probability")
    return p


def parity(exchange, expected, reference, candidate, atol):
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("Choose a finite absolute tolerance >= 0")
    schema = load(exchange / "schema.json", expected)
    query = exchange / "query.csv"
    ids = pd.read_csv(query, usecols=["token"], dtype={"token": str}).token
    if (ids.empty or ids.isna().any() or not ids.is_unique
            or sha(query) != schema["query"] or sha(exchange / "fit.csv") != schema["fit"]):
        raise ValueError("Exchange changed or invalid tokens")
    outputs = [reference, candidate]
    hashes = [sha(p) for p in outputs]
    a, b = [predictions(p, ids.tolist(), schema["columns"]) for p in outputs]
    if hashes != [sha(p) for p in outputs]:
        raise ValueError("Prediction changed during comparison")
    shift = np.max(np.abs(a - b), axis=1)
    flips = int((a.argmax(1) != b.argmax(1)).sum()) if a.shape[1] > 1 else None
    return dict(exchange=expected, reference=hashes[0], candidate=hashes[1],
                rows=len(shift), max_abs=float(shift.max()), p99_abs=float(np.quantile(shift, .99)),
                changed_classes=flips, outside=int((shift > atol).sum()), atol=atol,
                ok=bool(shift.max() <= atol and not flips))


def native(entry, d):
    name, source, csv = entry
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", name) or name in (
        *mechanisms.NAMES,
        "file",
        "allow_pickle",
    ):
        raise ValueError("Give each external model a distinct non-reserved name")
    provenance = dict(
        code=sha(source), forecast=sha(csv), status="externally supplied, no independent refit"
    )
    p = predictions(csv, tokens(d), ["token", *fields(d)])
    if sha(source) != provenance["code"] or sha(csv) != provenance["forecast"]:
        raise ValueError("Changed external input")
    return name, p, provenance


def select(d, card, bank, control):
    """Only receives check forecasts. The audit never selects, ranks or trains."""
    if control not in bank:
        raise ValueError("Missing control forecast")
    loss = {k: evaluate(d, card["domain"], d.check, p) for k, p in bank.items()}
    active = control
    info = {}
    for k, v in loss.items():
        ref = loss[control]
        gain = relative_gain(d, ref, v)
        bound = None if k == control else lower_gain(d, ref, v, max(1, len(bank) - 1))
        ok = (
            gain is not None
            and gain > d.spec.margin
            and (card.get("purpose") in ("competition", "contest") or (bound is not None and bound > 0))
        )
        if ok and v.mean() < loss[active].mean():
            active = k
        info[k] = dict(
            score=value(d, card["domain"], v),
            gain=gain,
            lower=bound,
            eligible=bool(ok or k == control),
            changed=int(np.any(np.abs(bank[k] - bank[control]) > 1e-9, axis=1).sum()),
        )
    return dict(selected=active, control=control, check=info)


def compute(d, card, entries, control, builtin):
    until = monotonic() + card["seconds"]
    expected = len(entries) + (len(mechanisms.NAMES) if builtin else 0)
    if not 2 <= expected <= card["trials"]:
        raise ValueError("Reserve one trial per forecast, including the control and six for local discovery")
    bank, meta = {}, {}
    formula = None
    with threadpool_limits(1):
        for row in entries:
            k, p, source = native(row, d)
            if k in bank:
                raise ValueError("Duplicate candidate name")
            bank[k] = p
            meta[k] = source
        if builtin:
            local, formula = mechanisms.compute(masked(d, d.search), until)
            bank.update(local)
        n = len(d.check)
        decision = select(masked(d, d.check), card, {k: p[:n] for k, p in bank.items()}, control)
    if monotonic() > until:
        raise TimeoutError("Search over budget. Holdout remains closed.")
    return bank, dict(**decision, formula=formula, external=meta)


def freeze(root, data, card, entries=(), control="linear", builtin=True):
    start = monotonic()
    digest = sha(data)
    code = sources()
    d = design(data, card)
    bank, info = compute(d, card, entries, control, builtin)
    if code != sources() or digest != sha(data):
        raise ValueError("Changed data or code")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (root / "predictions.npz").open("xb") as f:
        np.savez_compressed(f, **bank)
    return save(
        root / "choice.json",
        dict(
            schema="rigorml.open/1",
            card=card,
            roles=d.roles,
            data=digest,
            source=code,
            forecasts=sha(root / "predictions.npz"),
            elapsed=monotonic() - start,
            **info,
        ),
    )


def audit(root, data, expected, entries=()):
    row = load(root / "choice.json", expected)
    path = root / "predictions.npz"
    if row["source"] != sources() or row["data"] != sha(data) or row["forecasts"] != sha(path):
        raise ValueError("Changed data, implementation or frozen predictions")
    card = row["card"]
    d = design(data, card)
    bank, info = compute(d, card, entries, row["control"], row["formula"] is not None)
    if any(encode(row[k]) != encode(v) for k, v in info.items()):
        raise ValueError("Selection or external input differs from receipt")
    with np.load(path, allow_pickle=False) as bundle:
        if set(bank) != set(bundle.files) or any(not np.array_equal(bundle[k], p) for k, p in bank.items()):
            raise ValueError("Refit parity failed")
    n = len(d.check)
    loss = {k: evaluate(d, card["domain"], d.audit, p[n:]) for k, p in bank.items()}
    c, k = row["control"], row["selected"]
    scores = {name: value(d, card["domain"], v) for name, v in loss.items()}
    contrasts = [(c, k)]
    if row["formula"]:
        contrasts.extend(
            [("linear", "numerator"), ("linear", "gain"), ("linear", "separate"), ("separate", "joint")]
        )
    diffs = [
        dict(
            control=a, candidate=b, gain=relative_gain(d, loss[a], loss[b]), **interval(d, loss[a], loss[b])
        )
        for a, b in contrasts
    ]
    report = dict(
        receipt=expected,
        control=c,
        selected=k,
        metric=card["contract"]["metric"],
        family=card["family"],
        scores=scores,
        comparisons=diffs,
        external=list(row["external"]),
        note="Only the first contrast is primary. Other results are descriptive. No external model was refitted.",
    )
    if (
        row["data"] != sha(data)
        or sha(root / "choice.json") != expected
        or sha(path) != row["forecasts"]
        or row["source"] != sources()
    ):
        raise ValueError("Changed data, implementation or report inputs")
    dest = root / "audit.json"
    if dest.exists():
        if dest.read_bytes() != encode(report):
            raise ValueError("Changed audit")
    else:
        publish(dest, encode(report))
    return report


def bind(cmds):
    t = cmds.add_parser("open", help="Compare original model forecasts and generated mechanisms")
    s = t.add_subparsers(dest="step", required=True)
    compare = s.add_parser("parity", help="Compare external forecasts without reading holdout labels")
    compare.add_argument("exchange", type=Path)
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--expect", required=True, help="Pinned export receipt")
    compare.add_argument("--atol", type=float, required=True, help="Max absolute difference per value")
    inspect = s.add_parser("inspect", help="Fingerprint a CSV on this host before training")
    inspect.add_argument("data", type=Path)
    inspect.add_argument("--precision", choices=("default", "round_trip"), default="round_trip")
    for name in ("export", "freeze", "audit"):
        p = s.add_parser(name)
        p.add_argument("root", type=Path)
        p.add_argument("data", type=Path)
        if name != "audit":
            p.add_argument("card", type=Path)
        else:
            p.add_argument("--expect", required=True)
        if name != "export":
            p.add_argument(
                "--entry", nargs=3, action="append", default=[], metavar=("NAME", "CODE", "PREDICTIONS")
            )
        if name == "freeze":
            p.add_argument("--control", default="linear")
            p.add_argument("--external-only", action="store_true")


def main(a):
    if a.step == "parity":
        result = parity(a.exchange, a.expect, a.reference, a.candidate, a.atol)
        print(json.dumps(result, indent=2))
        if not result["ok"]:
            raise SystemExit(1)
        return
    if a.step == "inspect":
        result = {"csv_receipt": table_receipt(a.data, a.precision)[1]}
    elif a.step == "audit":
        result = audit(a.root, a.data, a.expect, a.entry)
    else:
        card = json.loads(a.card.read_bytes())
        if a.step == "export":
            result = dict(receipt=export(a.root, a.data, card))
        else:
            result = dict(receipt=freeze(a.root, a.data, card, a.entry, a.control, not a.external_only))
    print(json.dumps(result, allow_nan=False, indent=2))
