"""An exact check for small rational feature identities. No evaluation of source code."""

import ast
from fractions import Fraction
import json
from pathlib import Path
import re

from .seal import save


# Map a sorted tuple of factors to its rational coefficient. Empty map means zero.
ONE = {(): Fraction(1)}


def accumulate(p, key, value):
    if len(key) > 24 or max(value.numerator.bit_length(), value.denominator.bit_length()) > 1024:
        raise ValueError("Degree or coefficient exceeds the algebra budget")
    if value:
        p[key] = value
    else:
        p.pop(key, None)
    if len(p) > 512:
        raise ValueError("Too many expanded terms")


def add(a, b, sign=1):
    out = a.copy()
    for k, v in b.items():
        accumulate(out, k, out.get(k, 0) + sign * v)
    return out


class Ring:
    def __init__(self):
        self.budget = 80000
        self.names = set()

    def mul(self, a, b):
        self.budget -= len(a) * len(b)
        if self.budget < 0:
            raise ValueError("Expansion budget exhausted")
        out = {}
        for x, v in a.items():
            for y, w in b.items():
                k = tuple(sorted(x + y))
                accumulate(out, k, out.get(k, 0) + v * w)
        return out

    def parse(self, s):
        if not isinstance(s, str) or len(s) > 400 or not re.fullmatch(r"[a-zA-Z0-9_ +*/()-]+", s):
            raise ValueError("Use simple polynomial syntax")
        try:
            root = ast.parse(s.strip(), mode="eval")
        except (SyntaxError, RecursionError) as err:
            raise ValueError("Invalid polynomial") from err
        if sum(1 for _ in ast.walk(root)) > 160:
            raise ValueError("Expression is too complex")
        return self.expand(root.body)

    def expand(self, n):
        if isinstance(n, ast.Constant) and type(n.value) is int and n.value.bit_length() <= 64:
            return {(): Fraction(n.value)} if n.value else {}
        if isinstance(n, ast.Name):
            self.names.add(n.id)
            if len(self.names) > 12:
                raise ValueError("Use at most 12 variables")
            return {(n.id,): Fraction(1)}
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return add({}, self.expand(n.operand), -1)
        if isinstance(n, ast.BinOp):
            left = self.expand(n.left)
            if isinstance(n.op, ast.Pow):
                if not (
                    isinstance(n.right, ast.Constant)
                    and type(n.right.value) is int
                    and 0 <= n.right.value <= 12
                ):
                    raise ValueError("Use powers from 0 to 12")
                out = ONE
                for _ in range(n.right.value):
                    out = self.mul(out, left)
                return out
            right = self.expand(n.right)
            if isinstance(n.op, ast.Mult):
                return self.mul(left, right)
            if isinstance(n.op, (ast.Add, ast.Sub)):
                return add(left, right, -1 if isinstance(n.op, ast.Sub) else 1)
            if isinstance(n.op, ast.Div) and set(right) == {()}:
                return self.mul(left, {(): 1 / right[()]})
        raise ValueError(
            "Only integer constants, names, +, -, *, nonzero scalar division and ** are allowed"
        )


def fix(poly, name, value):
    out = {}
    for key, c in poly.items():
        other = tuple(k for k in key if k != name)
        accumulate(out, other, out.get(other, 0) + c * value ** key.count(name))
    return out


def witness(polys, names):
    # Avoid zeros of the difference AND either denominator. At most the sum of
    # their degrees can make a nonzero polynomial identically zero at this step.
    point = {}
    for x in sorted(names):
        bound = sum(max(k.count(x) for k in p) for p in polys)
        for t in range(1, bound + 2):
            new = [fix(p, x, t) for p in polys]
            if all(new):
                point[x], polys = t, new
                break
        else:
            raise ArithmeticError("Could not construct a witness")
    return point


def value(poly, point):
    for x, t in point.items():
        poly = fix(poly, x, t)
    return poly.get((), 0)


def verify(claim):
    if set(claim) - {"left", "right", "left_den", "right_den"}:
        raise ValueError("Unknown field in the relation")
    ring = Ring()
    a, b = ring.parse(claim["left"]), ring.parse(claim["right"])
    c, d = ring.parse(claim.get("left_den", "1")), ring.parse(claim.get("right_den", "1"))
    if not c or not d:
        raise ValueError("Identically zero denominator")
    diff = add(ring.mul(a, d), ring.mul(b, c), -1)
    point = witness([c, d] + ([diff] if diff else []), ring.names)
    left, right = value(a, point) / value(c, point), value(b, point) / value(d, point)
    if bool(diff) != (left != right):
        raise ArithmeticError("Witness failed exact substitution")
    return dict(
        schema=1,
        claim=claim,
        identity=not diff,
        variables=sorted(ring.names),
        scope="Real inputs where both denominators are nonzero. No inference about floating point, data support, causality or predictive value.",
        terms=len(diff),
        counterexample=None if not diff else dict(inputs=point, left=str(left), right=str(right)),
    )


def bind(cmds):
    p = cmds.add_parser("identity", help="Normalize two exact rational features or return a counterexample")
    p.add_argument("claim", type=Path)
    p.add_argument("out", type=Path)


def main(a):
    outcome = verify(json.loads(a.claim.read_bytes()))
    print(json.dumps(dict(receipt=save(a.out, outcome), **outcome)))
