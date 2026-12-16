"""Recover local evidence without importing project code or loading model files."""

import ast
from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import warnings

from . import omissions

SKIP = {
    "node_modules",
    "__pycache__",
    "venv",
    "site-packages",
    "dist",
    "build",
    "wandb-artifacts",
    "checkpoints-cache",
    "credentials",
    "secrets",
}
SECRET = re.compile(
    r"(^|[._-])(secrets?|credentials?|tokens?|passwords?|private[-_]key|auth|api[-_]key)([._-]|$)",
    re.I,
)
DEV = ("dev", "development", "validation", "oof")
LOGS = {
    "results",
    "metrics",
    "trials",
    "history",
    "experiments",
    "runs",
    "scores",
    "events",
}
FAILURES = {
    "memory": r"out of memory|MemoryError|ResourceExhaustedError",
    "numerics": r"non.?finite|FloatingPointError|(?:loss|score)\s*[:=]\s*(?:nan|inf)\b",
    "timeout": r"TimeoutError|timed out|deadline exceeded",
    "input": r"FileNotFoundError|KeyError|ParserError|shape mismatch",
    "dependency": r"ModuleNotFoundError|ImportError",
    "exception": r"Traceback \(most recent call last\)",
}
LIMIT = 2 * 1024**2
TOTAL = 48 * 1024**2
MAX_FILES = 4000


def identifier(value):
    if type(value) not in (str, int):
        return None
    s = str(value).strip()
    if re.fullmatch(r"[\w.+@-]{1,96}", s) and not SECRET.search(s):
        return s


def code(text, domain, cell=None):
    """Report source locations and reasons to inspect. Never infer execution."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(text)
    except (ValueError, SyntaxError, RecursionError, OverflowError):
        return [dict(kind="unparsed", cell=cell)]
    hits = []
    splits = [
        n.lineno for n in ast.walk(tree) if omissions.method(n) == "train_test_split"
    ]
    # Splitting indices first does not protect a transform still fit on the full array.
    indexed = {}
    split_names = set()
    for stmt in ast.walk(tree):
        if (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Call)
            and omissions.method(stmt.value) == "train_test_split"
        ):
            split_names.update(
                n.id
                for dest in stmt.targets
                for n in ast.walk(dest)
                if isinstance(n, ast.Name)
            )
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and isinstance(node.slice, ast.Name)
            and node.slice.id in split_names
        ):
            indexed[node.value.id] = max(node.lineno, indexed.get(node.value.id, 0))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = (
                [node.module]
                if isinstance(node, ast.ImportFrom) and node.module
                else [a.name for a in node.names]
            )
            for mod in modules:
                if identifier(mod):
                    hits.append(
                        dict(kind="import", module=mod, cell=cell, line=node.lineno)
                    )
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ) and identifier(node.name):
            hits.append(
                dict(kind="definition", name=node.name, cell=cell, line=node.lineno)
            )

        if not isinstance(node, ast.Call):
            continue
        api = omissions.method(node)
        lines = []
        if api in ("fit_transform", "fit_resample") and any(
            node.lineno < line for line in splits
        ):
            lines.append("transform-before-split")
        elif (
            api in ("fit_transform", "fit_resample")
            and node.args
            and isinstance(node.args[0], ast.Name)
            and indexed.get(node.args[0].id, 0) > node.lineno
        ):
            lines.append("transform-before-indexing")
        if api in {
            "fit",
            "fit_transform",
            "fit_predict",
            "train",
            "predict",
            "predict_proba",
            "train_test_split",
            "TimeSeriesSplit",
            "KFold",
            "cross_val_score",
            "read_csv",
            "read_parquet",
            "save_model",
            "evaluate",
            "score",
            "merge_asof",
            "backward",
            "load_state_dict",
            "GridSearchCV",
            "partial_fit",
        }:
            lines.append(api)
        if api in {"fit", "fit_transform", "fit_predict", "partial_fit", "train"}:
            names = [
                v.id
                for arg in node.args[:2]
                for v in ast.walk(arg)
                if isinstance(v, ast.Name)
            ]
            if any(
                re.search(r"(^|_)(test|holdout|valid|validation|val)(_|$)", v, re.I)
                for v in names
            ):
                lines.append("held-name-in-fit")
        if domain in ("series", "market"):
            kw = {k.arg: k.value for k in node.keywords}
            if api == "train_test_split" and not (
                isinstance(kw.get("shuffle"), ast.Constant)
                and kw["shuffle"].value is False
            ):
                lines.append("check-shuffle")
            if (
                api == "rolling"
                and isinstance(kw.get("center"), ast.Constant)
                and kw["center"].value is True
            ):
                lines.append("centered-window")
            if api == "shift":
                amount = kw.get("periods", node.args[0] if node.args else None)
                if isinstance(amount, ast.UnaryOp) and isinstance(amount.op, ast.USub):
                    lines.append("forward-shift")
            if (
                api == "merge_asof"
                and isinstance(kw.get("direction"), ast.Constant)
                and kw["direction"].value in ("nearest", "forward")
            ):
                lines.append("future-join")
        lines.extend(k for k, _ in omissions.matches(node))
        for kind in dict.fromkeys(lines):
            hits.append(dict(kind=kind, cell=cell, line=node.lineno))
    return hits


def source(text, notebook, domain):
    if not notebook:
        return code(text, domain)
    hits = []
    for idx, cell in enumerate(json.loads(text)["cells"], 1):
        if cell.get("cell_type") != "code":
            continue
        hits.extend(code("".join(cell["source"]), domain, idx))
        if any(o.get("output_type") == "error" for o in cell.get("outputs", [])):
            hits.append(dict(kind="cell-error", cell=idx))
    return hits


def role(path):
    suffix = path.suffix.lower()
    stem = path.stem.lower()
    if suffix in (".ipynb", ".py"):
        return "source"
    if suffix == ".log" or path.name in ("stderr.txt", "stdout.txt"):
        return "log"
    if suffix in (".csv", ".jsonl", ".json") and stem in LOGS:
        return "history"
    if suffix == ".json" and stem in (
        "choice",
        "complete",
        "summary",
        "status",
        "request",
        "progress",
        "plan",
        "decision",
    ):
        return "run"
    if suffix in (
        ".json",
        ".toml",
        ".yaml",
        ".yml",
        ".ini",
        ".cfg",
        ".lock",
    ) or path.name.startswith("requirements"):
        return "config"
    if suffix in (".md", ".rst", ".r", ".jl", ".sh", ".sql", ".scala", ".cpp", ".rs"):
        return "reference"
    if suffix in (
        ".pt",
        ".pth",
        ".pkl",
        ".bin",
        ".joblib",
        ".onnx",
        ".safetensors",
        ".ckpt",
        ".h5",
        ".cbm",
    ):
        return "model"
    if suffix in (".parquet", ".csv", ".npz", ".arrow", ".tsv", ".feather", ".npy"):
        return "data"


def records(text, suffix):
    if suffix == ".csv":
        yield from csv.DictReader(io.StringIO(text))
    elif suffix == ".jsonl":
        for line in text.splitlines():
            if line.strip():
                yield json.loads(line)
    else:
        obj = json.loads(text)
        if isinstance(obj, dict):
            obj = obj.get("runs", [obj])
        if not isinstance(obj, list):
            raise ValueError("Unsupported history")
        yield from obj


def trial(row, path, index):
    if not isinstance(row, dict):
        raise ValueError("Invalid trial")
    out = dict(path=path, record=index)
    for k in (
        "method",
        "metric",
        "direction",
        "status",
        "panel",
        "data_id",
        "split_id",
        "evaluator",
        "seed",
        "fold",
    ):
        out[k] = identifier(row.get(k))
    score = row.get("score")
    if out["panel"] in DEV and type(score) in (str, int, float):
        try:
            if math.isfinite(float(score)):
                out["score"] = float(score)
        except (OverflowError, ValueError):
            pass
    return out


def development(obj):
    card = obj.get("card")
    if not isinstance(card, dict) or not isinstance(card.get("contract"), dict):
        return {}
    result = dict(
        domain=identifier(card.get("domain")),
        metric=identifier(card["contract"].get("metric")),
        split=identifier(card["contract"].get("split")),
        data_id=identifier(obj.get("data")),
    )

    def number(x):
        return type(x) in (float, int) and abs(x) < float("inf")

    if number(obj.get("check")):
        result["check"] = obj["check"]
    detail = obj.get("detail")
    if isinstance(detail, dict) and isinstance(detail.get("development"), dict):
        stats = detail["development"]
        result["tried"] = [k for k in stats if identifier(k)][:100]
        if result["domain"] == "market":
            result["market"] = {
                k: {
                    field: v[field]
                    for field in (
                        "actions",
                        "midpoint_bps",
                        "gross_bps",
                        "net_bps",
                        "late_net_bps",
                        "stress_fee_bps",
                    )
                    if number(v.get(field))
                }
                for k, v in stats.items()
                if k in result["tried"] and isinstance(v, dict)
            }
    return result


def runs(files, docs):
    """Check local run consistency only. A matching pair of local hashes is not external trust."""
    found = []
    for key in sorted(docs):
        path = Path(key)
        obj = docs[key]
        if path.name == "status.json":
            status = identifier(obj.get("status"))
            if status:
                found.append(dict(path=key, state=status, kind="reported-status"))
        if path.name != "choice.json":
            continue

        def nearby(name):
            return (path.parent / name).as_posix()

        stamp = docs.get(nearby("complete.json"))
        summary = docs.get(nearby("summary.json"), {})
        state = "unconfirmed"
        if stamp is not None:
            state = "inconsistent"
            if (
                stamp.get("receipt") == files[key]["sha256"] == summary.get("receipt")
                and all(
                    stamp.get(f) and stamp[f] == files.get(nearby(f), {}).get("sha256")
                    for f in ("summary.json", "report.md")
                )
                and identifier(obj.get("selected"))
                and summary.get("selected") == obj.get("selected")
            ):
                state = "local-match"
        elif nearby("complete.json") in files:
            state = "inconsistent"
        found.append(
            dict(
                kind="choice",
                path=key,
                state=state,
                selected=identifier(obj.get("selected")),
                receipt=files[key]["sha256"],
                development=development(obj) if state != "inconsistent" else {},
            )
        )
    return found


def inspect(root, domain, exclude=()):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Use a project directory")
    skipped = Counter()
    files, docs, history = {}, {}, []
    used = 0

    def inaccessible(_):
        skipped["unreadable"] += 1

    def ignore(path):
        name = path.name
        rel = path.relative_to(root).as_posix()
        if (
            rel == ".rigorml-runs/tool"
            or rel in exclude
            or name.lower() in SKIP
            or path.is_symlink()
            or (name.startswith(".") and name != ".rigorml-runs")
            or SECRET.search(name)
            or not rel.isprintable()
        ):
            skipped["excluded"] += 1
            return True
        return False

    for folder, dirs, names in os.walk(root, onerror=inaccessible):
        parent = Path(folder)
        dirs[:] = sorted(d for d in dirs if not ignore(parent / d))
        if len(files) >= MAX_FILES:
            skipped["inventory-limit"] += 1
            break
        for name in sorted(names):
            if len(files) >= MAX_FILES:
                skipped["inventory-limit"] += 1
                break
            path = parent / name
            if ignore(path) or not path.is_file() or not (kind := role(path)):
                continue
            key = path.relative_to(root).as_posix()
            entry = files[key] = dict(role=kind)
            try:
                entry["bytes"] = size = path.stat().st_size
                if kind in ("data", "model"):
                    entry["metadata_only"] = True
                    continue
                if size > LIMIT or used + size > TOTAL:
                    skipped["size"] += 1
                    entry["metadata_only"] = True
                    continue
                with path.open("rb") as stream:
                    raw = stream.read(LIMIT + 1)
                used += len(raw)
                if len(raw) != size:
                    raise ValueError("Changed file")
                entry["sha256"] = hashlib.sha256(raw).hexdigest()
                if kind in ("config", "reference") or name in (
                    "request.json",
                    "plan.json",
                    "decision.json",
                ):
                    continue
                text = raw.decode("utf-8-sig")
                if kind == "source":
                    hits = source(text, path.suffix.lower() == ".ipynb", domain)
                    if hits:
                        entry["sites"] = hits[:100]
                        if len(hits) > 100:
                            skipped["sites"] += len(hits) - 100
                if kind == "run":
                    record = json.loads(text)
                    if isinstance(record, dict):
                        docs[key] = record
                if kind == "history":
                    rows = []
                    for i, row in enumerate(records(text, path.suffix.lower()), 1):
                        if len(history) + len(rows) >= 10000:
                            raise ValueError("History limit")
                        rows.append(trial(row, key, i))
                    history.extend(rows)
                if kind == "log":
                    entry["signals"] = [
                        k
                        for k, pattern in FAILURES.items()
                        if re.search(pattern, text, re.I)
                    ]
            except (
                OSError,
                ValueError,
                TypeError,
                AttributeError,
                KeyError,
                csv.Error,
                RecursionError,
                OverflowError,
            ):
                skipped["unreadable"] += 1
                entry["unreadable"] = True
    return dict(
        files=files, skipped=dict(skipped), runs=runs(files, docs), trials=history
    )
