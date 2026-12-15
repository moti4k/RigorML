"""Generate bounded residual corrections from a project's own numeric signals.

The base predictor must be frozen out of sample before fitting here. Neither this
module nor the expression language loads user code or queries an external index.
"""

from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import pandas as pd
from . import seal


# A tree contains only column positions or [operation, left, right]. Interior
# values saturate so one tiny denominator or a long product cannot explode.
def _apply(op, a, b):
    if op == "product":
        x = a * b
    elif op == "gate":
        x = a / (1 + b * b)
    elif op == "contrast":
        x = abs(a - b)
    elif op == "consensus":
        x = (a + b) / (1 + abs(a - b))
    else:
        raise ValueError("Unknown operator")
    return np.clip(x, -8, 8)


def _tree(t, z, depth=0):
    if type(t) is int and 0 <= t < z.shape[1]:
        return z[:, t]
    if depth >= 5 or not isinstance(t, list) or len(t) != 3:
        raise ValueError("Invalid tree")
    return _apply(t[0], _tree(t[1], z, depth + 1), _tree(t[2], z, depth + 1))


def _matrix(frame):
    if (
        not isinstance(frame, pd.DataFrame)
        or not frame.columns.is_unique
        or not 1 <= frame.shape[1] <= 16
    ):
        raise ValueError("Provide 1 to 16 distinct numeric signals")
    if not all(
        isinstance(s, str) and s.strip() and s.isprintable() for s in frame.columns
    ):
        raise ValueError("Name each signal")
    x = frame.to_numpy(dtype=float)
    if not len(x) or not np.isfinite(x).all() or np.max(abs(x)) > 1e30:
        raise ValueError("Provide finite, rescaled signals")
    return x


def _vector(v, n):
    x = np.asarray(v, dtype=float)
    if x.shape != (n,) or not np.isfinite(x).all() or np.max(abs(x)) > 1e30:
        raise ValueError("Expected one finite, rescaled value per row")
    return x


def _standard(x, center, scale):
    z = np.clip((x - center) / scale, -6, 6)
    return z, np.column_stack((np.ones(len(z)), z))


def _expand(layer, raw):
    for tree, a in layer:
        for i, b in raw:
            if type(tree) is not int or tree <= i:
                for op in ("product", "contrast", "consensus"):
                    yield [op, tree, i], _apply(op, a, b)
            yield ["gate", tree, i], _apply("gate", a, b)
            if type(tree) is not int:
                yield ["gate", i, tree], _apply("gate", b, a)


def derive(frame, base, target, *, rounds=3, width=4):
    """Yield the linear control then one nested-search champion per depth.

    Selection uses only the correction set. Residualizing against all linear
    terms rejects aliases like a binary feature squared. The sketch is a
    diversity heuristic on these rows, not a proof of symbolic equivalence.
    """
    if (
        type(rounds) is not int
        or not 1 <= rounds <= 5
        or type(width) is not int
        or not 1 <= width <= 12
    ):
        raise ValueError("Use 1–5 rounds and beam width 1–12")
    x = _matrix(frame)
    n = len(x)
    if n < max(32, 4 * (x.shape[1] + 1)):
        raise ValueError("Not enough independent correction rows for this many signals")
    residual = _vector(target, n) - _vector(base, n)
    scale = x.std(0)
    scale[scale <= 1e-12] = 1.0
    center = x.mean(0)
    z, design = _standard(x, center, scale)
    inv = np.linalg.pinv(design, rcond=1e-6)
    coef = inv @ residual
    error = residual - design @ coef
    model = dict(
        columns=list(frame.columns),
        center=center.tolist(),
        scale=scale.tolist(),
        limit=float(2 * np.sqrt(np.mean(residual**2))),
        linear=coef.tolist(),
        term=None,
        evaluated=0,
        distinct=0,
        depth=0,
    )
    yield dict(model)
    raw = list(enumerate(z.T))
    layer, seen = raw, set()
    best = 0.0
    # Compare directions up to scale, offset, sign and the affine control.
    for depth in range(1, rounds + 1):
        pool = []
        for tree, t in _expand(layer, raw):
            model["evaluated"] += 1
            projection = inv @ t
            h = t - design @ projection
            norm = float(np.linalg.norm(h))
            if norm <= 1e-6 * np.sqrt(n):
                continue
            unit = h / norm
            oriented = unit if unit[np.argmax(abs(unit))] >= 0 else -unit
            key = sha256(np.rint(oriented * 1e7).astype("<i8").tobytes()).digest()
            if key in seen:
                continue
            seen.add(key)
            effect = float(unit @ error)
            score = abs(effect)
            if score > best:
                best = score
                model["term"] = dict(
                    tree=tree, projection=projection.tolist(), weight=effect / norm
                )
                model["depth"] = depth
            pool.append((score, tree, t))
            pool.sort(key=lambda r: -r[0])
            del pool[width:]
        layer = [(tree, t) for score, tree, t in pool]
        model["distinct"] = len(seen)
        yield dict(model)


def predict(model, frame, base):
    x = _matrix(frame)
    if list(frame.columns) != model["columns"]:
        raise ValueError("Preserve signal names and order")
    z, design = _standard(x, model["center"], model["scale"])
    correction = design @ model["linear"]
    term = model["term"]
    if term:
        correction += (_tree(term["tree"], z) - design @ term["projection"]) * term[
            "weight"
        ]
    out = _vector(base, len(x)) + np.clip(correction, -model["limit"], model["limit"])
    if not np.isfinite(out).all():
        raise ValueError("Non-finite prediction")
    return out


def describe(model):
    def show(t):
        if type(t) is int:
            return model["columns"][t]
        return f"{t[0]}({show(t[1])}, {show(t[2])})"

    return show(model["term"]["tree"]) if model["term"] else "linear only"


def bind(cmds):
    p = cmds.add_parser(
        "synthesize", help="Propose corrections on disjoint regression rows"
    )
    p.add_argument("fit", type=Path)
    p.add_argument("query", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--width", type=int, default=4)


def main(a):
    import tempfile
    from threadpoolctl import threadpool_limits

    if a.output.exists():
        raise ValueError("Choose a fresh output directory")
    hashes = [seal.sha(p) for p in (a.fit, a.query)]
    fit, query = [
        pd.read_csv(p, dtype={"token": str}, keep_default_na=False)
        for p in (a.fit, a.query)
    ]
    if not {"token", "target", "base"} <= set(fit) or set(query) != set(fit) - {
        "target"
    }:
        raise ValueError(
            "Supply token, base and signals on both sides, target only on correction rows"
        )
    keys = pd.concat([fit.token, query.token])
    if not keys.is_unique or not keys.str.strip().ne("").all():
        raise ValueError("Tokens must be unique and disjoint")
    base, target = fit.pop("base"), fit.pop("target")
    fit.pop("token")
    values = pd.DataFrame(dict(token=query.pop("token"), base=query.pop("base")))
    with threadpool_limits(limits=1):
        stages = list(derive(fit, base, target, rounds=a.rounds, width=a.width))
        for i, m in enumerate(stages):
            values["linear" if i == 0 else f"round_{i}"] = predict(
                m, query, values.base
            )
    a.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        folder = Path(tmp) / "run"
        folder.mkdir(mode=0o700)
        path = folder / "predictions.csv"
        values.to_csv(path, index=False)
        if hashes != [seal.sha(p) for p in (a.fit, a.query)]:
            raise ValueError("Data changed while generating proposals")
        receipt = seal.save(
            folder / "models.json",
            dict(
                inputs=hashes,
                code=seal.sha(__file__),
                predictions=seal.sha(path),
                width=a.width,
                stages=stages,
            ),
        )
        folder.rename(a.output)
    print(
        json.dumps(
            dict(
                receipt=receipt,
                expressions=[describe(m) for m in stages],
                status="proposals only",
                next="Compare with the base and linear ablation on fresh units. Check prior work separately.",
            )
        )
    )
