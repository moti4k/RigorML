"""Compare static implementation clues against a supplied description. No notebook execution."""

import ast
from hashlib import sha256
import json
from pathlib import Path
import re
import warnings

from ..campaign.techniques import code_units

# Synonyms are a recall aid. The source locator and alternative experiment matter more.
CHECKS = {
    "lagged-window": (
        r"(?:lag|shift|past|previous|сдвиг|лаг).{0,90}(?:roll|window|moving|окн|скольз)|(?:roll|window|moving|скольз).{0,90}(?:lag|shift|previous|сдвиг|лаг)",
        "Compare a lag alone, a shifted rolling summary, and both at a known horizon. Check grouping and cutoff.",
    ),
    "tweedie-objective": (
        r"tweedie|твид[иь]",
        "Keep rows and features fixed. Compare this loss against a squared-error model. Check target support and zeros.",
    ),
    "early-stopping": (
        r"early.stop|patience|ранн.{0,12}останов",
        "Use an inner validation window for stopping. Compare against a fixed training length on an outer split.",
    ),
    "nbeats-ensemble": (
        r"n.?beats.{0,45}(ensemble|blend|ансамб)|ансамб.{0,45}n.?beats",
        "Compare the multi-model forecast to its individual members under a common compute cap.",
    ),
    "mean-ratio": (
        r"ratio of means|multiplicative|mean ratio|отношен.{0,8}средн",
        "Check whether a ratio of means calibrates predictions. Fit on held development predictions, guard near zero and preserve an unscaled control.",
    ),
    "group-transform": (
        r"group.{0,60}(stat|transform|aggregat|encod)|per.series|групп.{0,60}(преобраз|статист|агрег)",
        "Check group boundaries and future leakage. Remove group features while preserving past-only inputs.",
    ),
    "probability-calibration": (
        r"calibrat|калибров",
        "Evaluate probability calibration on an independent split with a proper score and a raw probability control.",
    ),
    "group-validation": (
        r"group.{0,40}(split|fold|valid|cv)|leave.one.group|групп.{0,30}(разбиен|валидац)",
        "Check group overlap and compare a row split with complete unseen entities.",
    ),
    "gradient-clipping": (
        r"clip.{0,20}(grad|norm)|grad.{0,20}clip|огранич.{0,20}градиент",
        "Compare gradient norms and instability at matched updates and learning rates with clipping disabled.",
    ),
}


def method(node):
    if not isinstance(node, ast.Call):
        return ""
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")


def matches(node):
    if isinstance(node, ast.Dict):
        for k, v in zip(node.keys, node.values):
            if (
                isinstance(k, ast.Constant)
                and k.value in ("loss", "objective")
                and isinstance(v, ast.Constant)
                and v.value == "tweedie"
            ):
                yield "tweedie-objective", v
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Div)
        and method(node.left) == method(node.right) == "mean"
    ):
        yield "mean-ratio", node
    if not isinstance(node, ast.Call):
        return
    api = method(node)
    if (
        api == "rolling"
        and isinstance(node.func, ast.Attribute)
        and method(node.func.value) == "shift"
    ):
        yield "lagged-window", node
    if api == "transform" and isinstance(node.func, ast.Attribute):
        obj = node.func.value
        while isinstance(obj, ast.Subscript):
            obj = obj.value
        if method(obj) == "groupby":
            yield "group-transform", node
    kinds = {
        "NBEATSEnsembleEstimator": "nbeats-ensemble",
        "early_stopping": "early-stopping",
        "EarlyStopping": "early-stopping",
        "GroupKFold": "group-validation",
        "StratifiedGroupKFold": "group-validation",
        "CalibratedClassifierCV": "probability-calibration",
        "clip_grad_norm_": "gradient-clipping",
    }
    if api in kinds:
        yield kinds[api], node
    for kw in node.keywords:
        if (
            kw.arg in ("objective", "loss")
            and isinstance(kw.value, ast.Constant)
            and kw.value.value == "tweedie"
        ):
            yield "tweedie-objective", kw.value
        if (
            kw.arg == "early_stopping_rounds"
            and isinstance(kw.value, ast.Constant)
            and type(kw.value.value) is int
            and kw.value.value > 0
        ):
            yield "early-stopping", kw.value


def inspect(path, description=None):
    with path.open("rb") as f:
        raw = f.read(32 * 1024**2 + 1)
    if len(raw) > 32 * 1024**2:
        raise ValueError("Provide a smaller source snapshot")
    nb = path.suffix == ".ipynb"
    doc = json.loads(raw) if nb else {"cells": []}
    if not isinstance(doc, dict) or not isinstance(doc.get("cells"), list):
        raise ValueError("Malformed notebook")
    markdown = []
    for cell in doc["cells"]:
        if isinstance(cell, dict) and cell.get("cell_type") == "markdown":
            text = cell.get("source", "")
            markdown.append(text if isinstance(text, str) else "".join(text))
    scope = "notebook_markdown" if nb else "module_docstring"
    found = {}
    failed = []
    total = 0
    for i, src in code_units(path, raw):
        total += 1
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(src)
        except (SyntaxError, ValueError, RecursionError):
            failed.append(i)
            continue
        if not nb:
            markdown.append(ast.get_docstring(tree) or "")
        for node in ast.walk(tree):
            for key, hit in matches(node):
                item = dict(cell=i, line=hit.lineno, end_line=hit.end_lineno, column=hit.col_offset)
                found.setdefault(key, []).append(item)
    prose = " ".join(markdown)
    if description is not None:
        scope = "supplied_description"
        prose = description
    prose = " ".join(prose.casefold().split())
    candidates = []
    for key, sites in sorted(found.items()):
        pattern, ablation = CHECKS[key]
        status = (
            "no_description"
            if not prose
            else ("term_found" if re.search(pattern, prose) else "review_gap")
        )
        candidates.append(dict(mechanism=key, comparison=status, sites=sites, test=ablation))
    stored = (
        sum(isinstance(c, dict) and c.get("cell_type") == "code" for c in doc["cells"]) if nb else 1
    )
    return dict(
        sha256=sha256(raw).hexdigest(),
        description=scope,
        prose_hash=sha256(prose.encode()).hexdigest() if prose else None,
        parsed=total - len(failed),
        unparsed=failed,
        skipped=stored - total,
        candidates=candidates,
        status="Static clues only. Review surrounding code and synonyms before claiming an omission or effect.",
    )


def bind(cmds):
    p = cmds.add_parser(
        "review-code", help="Inspect a Python file or notebook for mechanisms to compare with prose"
    )
    p.add_argument("source", type=Path)
    p.add_argument(
        "--description",
        type=Path,
        help="Use this account in place of notebook Markdown or the module docstring",
    )


def main(a):
    text = a.description.read_text(encoding="utf-8") if a.description else None
    print(json.dumps(inspect(a.source, text), indent=2, allow_nan=False))
