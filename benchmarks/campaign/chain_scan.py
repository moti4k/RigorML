"""Trace selected method chains in pinned notebooks by syntax, never by importing code."""
import argparse
import ast
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import warnings

from ml_system.campaign.techniques import code_units
from .notebook_pack import encode, rows

# Only calls linked by a direct receiver (possibly with column selection).
METHODS = set("""groupby agg aggregate transform rolling expanding ewm diff shift pct_change mean sum min max std
var quantile rank count cumsum cummax cummin cumcount nunique size first last unique unstack stack sort_values
resample asfreq to_datetime dropna isna notna isnull fillna bfill ffill interpolate clip apply map round log1p
astype sample reset_index set_index merge join merge_asof pivot_table drop_duplicates value_counts describe
corr cov median abs skew kurt normalize fit fit_transform predict predict_proba argmax softmax sigmoid squeeze
reshape transpose permute detach cpu numpy split encode tokenize lower replace strip extract get_dummies""".split())
HERE = Path(__file__).parent


def scan(raw):
    path = Path("entry.ipynb" if raw.lstrip().startswith(b"{") else "entry.py")
    chains, checks = [], []
    for cell, code in code_units(path, raw):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(code)
        except (ValueError, SyntaxError, RecursionError):
            continue
        nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and
                 isinstance(n.func, ast.Attribute) and n.func.attr in METHODS]
        parents, used = {}, set()
        for node in nodes:
            parent = node.func.value
            while isinstance(parent, ast.Subscript):
                parent = parent.value
            if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Attribute) and parent.func.attr in METHODS:
                parents[node] = parent
                used.add(parent)
            kw = {p.arg: p.value for p in node.keywords if p.arg}
            arg = kw.get("periods", node.args[0] if node.args else None)
            label = node.func.attr
            flags = []
            if label in ("shift", "diff", "pct_change") and isinstance(arg, ast.UnaryOp) and isinstance(
                    arg.op, ast.USub) and isinstance(arg.operand, ast.Constant) and isinstance(
                    arg.operand.value, (int, float)) and arg.operand.value > 0:
                flags.append("negative-period")
            if label == "rolling" and isinstance(kw.get("center"), ast.Constant) and kw["center"].value is True:
                flags.append("centered-window")
            if label == "bfill" or (label == "fillna" and isinstance(kw.get("method"), ast.Constant)
                                   and kw["method"].value in ("bfill", "backfill")):
                flags.append("backfill")
            if label == "merge_asof" and isinstance(kw.get("direction"), ast.Constant) and (
                    kw["direction"].value in ("nearest", "forward")):
                flags.append("inspect-clock")
            checks.extend([flag, cell or 0, node.func.end_lineno, node.func.end_col_offset] for flag in flags)
        for end in nodes:
            if end in used or end not in parents:
                continue
            chain = []
            node = end
            while node:
                chain.append([node.func.attr, node.func.end_lineno, node.func.end_col_offset])
                node = parents.get(node)
            chains.append([cell or 0, chain[::-1]])
    return chains, checks


def build(base, extra, out):
    inputs = [(base, HERE / "notebooks-c84-selection.jsonl.gz"), (extra, HERE / "notebooks-c110.jsonl.gz")]
    result, known = [], set()
    for cache, manifest in inputs:
        for record in rows(manifest):
            if record["status"] != "analyzed" or record["code_sha256"] in known:
                continue
            v = record["version"]
            raw = gzip.decompress((cache / f"{v}.gz").read_bytes())
            if sha256(raw).hexdigest() != record["sha256"]:
                raise ValueError(f"Changed notebook version {v}")
            known.add(record["code_sha256"])
            chains, checks = scan(raw)
            result.append(dict(id=record["code_sha256"][:16], version=v, chains=chains, checks=checks))
    out.write_bytes(gzip.compress(b"".join(encode(r)+b"\n" for r in result), mtime=0))
    counts = dict(records=len(result), sha256=sha256(out.read_bytes()).hexdigest(),
                  linked=sum(bool(r["chains"]) for r in result),
                  chains=sum(len(r["chains"]) for r in result),
                  patterns=len({tuple(site[0] for site in chain) for r in result for _, chain in r["chains"]}),
                  review_sites=dict(Counter(flag[0] for r in result for flag in r["checks"])))
    out.with_suffix("").with_suffix(".json").write_text(json.dumps(counts, indent=2, sort_keys=True)+"\n")
    print(counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("extra", type=Path)
    args = cli.parse_args()
    build(args.base, args.extra, HERE / "chains-c110.jsonl.gz")
