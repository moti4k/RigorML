"""C91. Explicit public downloads, optional CLI ballots, and a separate offline scorer."""
import argparse
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import random
import statistics
import subprocess
import tempfile

from .spot_archive import SYMBOLS, candles, digest, retrieve

BASE = Path(__file__).parent
RECEIPT = BASE / "trading-c91.json"
RESULTS = BASE / "trading-c91-results.json"
MODEL = "gpt-6.3-astra"
DATES = [date(2026, 6, 1) + timedelta(days=10 * i) for i in range(18)]
KEYS = "ABCDEF"


def save(file, value):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n")
    tmp.replace(file)


def names():
    for asset in SYMBOLS:
        for month in range(5, 12):
            yield asset, month, f"{asset}USDT-1d-2026-{month:02d}.zip"


def download(base):
    retrieve(base, names())
    _, hashes = read(base)
    print(f"Checked {len(hashes)} monthly files")


def read(base):
    raw, hashes = candles(base, names())
    return {a: {d: (bar[3], bar[4]) for d, bar in bars.items()}
            for a, bars in raw.items()}, hashes


def features(history, day):
    # The caller supplies only the prefix. Require 22 consecutive closes.
    px, volume = zip(*(history[day - timedelta(days=i)] for i in range(22)))
    return [round(100 * (px[0] / px[i] - 1), 2) for i in (1, 7, 21)] + [
        round(100 * statistics.stdev(px[i] / px[i + 1] - 1 for i in range(21)), 2),
        round(100 * (px[0] / max(px) - 1), 2),
        round(statistics.mean(volume[:3]) / statistics.mean(volume[3:21]), 2),
    ]


def packet(data, day, arm):
    order = sorted(SYMBOLS, key=lambda a: digest(f"91/{day}/{a}"))
    rows = {k: features({d: x for d, x in data[a].items() if d <= day}, day)
            for k, a in zip(KEYS, order, strict=True)}
    task = ("Offline numeric forecasting experiment. No external actions, tools, advice or orders. "
            "Each row is a different liquid crypto spot asset at the same UTC daily close t. "
            "Return the probability from 0 to 1 that its close at t+8 strictly exceeds its close at t+1. "
            "Use only these numbers. Columns: trailing 1, 7 and 21 day returns in percent, "
            "21 day sample daily volatility in percent, percent below the highest of 22 closes "
            "(nonpositive), last 3 days' mean base volume divided by the preceding 18 days' mean. ")
    if arm == "plain":
        task += "Make a direct forecast for each row."
    else:
        task += ("For each row consider a directional hypothesis, its strongest counterexample "
                 "and shared market exposure. Shrink uncertain forecasts toward 0.5.")
    items = list(rows.items())
    if arm == "reverse":
        items.reverse()
    return task + "\n" + "\n".join(f"{key} {row}" for key, row in items), dict(zip(KEYS, order)), rows


def jobs():
    return [(i, arm) for i in range(len(DATES)) for arm in
            (["plain", "review", "reverse"] if i % 3 == 0 else ["plain", "review"])]


def check_vote(probs):
    if (set(probs) != set(KEYS) or
            not all(type(p) in (int, float) and 0 <= p <= 1 for p in probs.values())):
        raise ValueError("Incomplete or invalid probability ballot")


def vote(prompt):
    spec = {"type": "object", "additionalProperties": False, "required": list(KEYS),
            "properties": {k: {"type": "number", "minimum": 0, "maximum": 1} for k in KEYS}}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "schema.json").write_text(json.dumps(spec))
        cmd = ["codex", "exec", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
               "-s", "read-only", "-m", MODEL, "-c", 'web_search="disabled"',
               "-c", 'model_reasoning_effort="low"', "--output-schema", str(path / "schema.json"),
               "--json", "-o", str(path / "result.json"), "-"]
        run = subprocess.run(cmd, input=prompt, text=True, capture_output=True, cwd=path, timeout=150)
        events = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
        if any(e.get("item", {}).get("type") not in (None, "agent_message", "reasoning")
               or e.get("model", MODEL) != MODEL for e in events):
            raise ValueError("Action or model mismatch during a blinded ballot")
        if run.returncode:
            raise RuntimeError([e.get("message", "")[:200] for e in events if e["type"] == "error"]
                               or f"CLI exit {run.returncode}")
        probs = json.loads((path / "result.json").read_bytes())
        check_vote(probs)
        usage, = [e["usage"] for e in events if e["type"] == "turn.completed"]
        return probs, usage


def predict(base):
    data, hashes = read(base)
    dest = base / "votes.json"
    logs = (json.loads(dest.read_bytes()) if dest.exists() else
            dict(model_requested=MODEL, inputs=hashes, ballots={}, failures=[],
                 cli=subprocess.check_output(["codex", "--version"], text=True).strip()))
    if logs["inputs"] != hashes or logs["model_requested"] != MODEL:
        raise ValueError("Cannot resume on changed inputs or model")
    work = jobs()
    random.Random(91).shuffle(work)
    for i, arm in work:
        prompt, _, _ = packet(data, DATES[i], arm)
        key = f"{i:02d}-{arm}"
        if key in logs["ballots"]:
            if logs["ballots"][key]["prompt_sha256"] != digest(prompt):
                raise ValueError("Prompt changed")
            continue
        if len(logs["failures"]) > 6:
            raise RuntimeError("Transport retries exhausted")
        try:
            probs, usage = vote(prompt)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            logs["failures"].append({"key": key, "error_type": type(e).__name__})
            save(dest, logs)
            raise
        logs["ballots"][key] = dict(prompt_sha256=digest(prompt), p=probs, usage=usage)
        save(dest, logs)
        print(len(logs["ballots"]), key, "recorded", flush=True)


def seal(base, votes):
    """Attach future returns only after all forecasts and their prompt hashes are frozen."""
    data, hashes = read(base)
    if hashes != votes["inputs"]:
        raise ValueError("Check input revisions")
    rounds = []
    for i, day in enumerate(DATES):
        forecast = {}
        for j, arm in jobs():
            if j != i:
                continue
            prompt, order, rows = packet(data, day, arm)
            vote_record = votes["ballots"][f"{i:02d}-{arm}"]
            if vote_record["prompt_sha256"] != digest(prompt):
                raise ValueError("Forecast was made against another prefix")
            forecast[arm] = {order[k]: v for k, v in vote_record["p"].items()}

        def targets(offset):
            def prices(a, step):
                return data[a][day + timedelta(days=offset + step)][0]
            return {a: prices(a, 7) / prices(a, 0) - 1 for a in SYMBOLS}

        # Rounded returns are also the inputs to the momentum control.
        forecast["momentum"] = {order[k]: 0.55 if rows[k][2] > 0 else 0.45 for k in KEYS}
        forecast["coin"] = dict.fromkeys(SYMBOLS, 0.5)
        end = datetime.combine(day, datetime.min.time(), timezone.utc) + timedelta(days=1)
        stamp = dict(available=end.isoformat(), decision=(end + timedelta(minutes=15)).isoformat())
        for col, offset in (("entry", 1), ("late_entry", 2), ("exit", 8), ("late_exit", 9)):
            stamp[col] = (end + timedelta(days=offset) - timedelta(microseconds=1)).isoformat()
        rounds.append({**stamp, "p": forecast, "return": targets(1), "late_return": targets(2)})
    return {**votes, "rounds": rounds}


def as_panel(receipt):
    rounds = [{**r, "p": {k: v for k, v in r["p"].items() if k != "reverse"}}
              for r in receipt["rounds"]]
    return dict(control="plain", candidate="review", threshold=0.55, cost_bp=[10, 25],
                universe=list(SYMBOLS), rounds=rounds)


def score(receipt):
    from ml_system.trading_panel import evaluate
    if (receipt["model_requested"] != MODEL or len(receipt["rounds"]) != len(DATES)
            or set(receipt["inputs"]) != {name for _, _, name in names()}
            or set(receipt["ballots"]) != {f"{i:02d}-{a}" for i, a in jobs()}
            or len(receipt["failures"]) > 6):
        raise ValueError("Incomplete records or wrong model")
    panel = as_panel(receipt)
    report = evaluate(panel)
    changes, flips = [], 0
    for i, r in enumerate(receipt["rounds"]):
        day = DATES[i]
        end = datetime.combine(day, datetime.min.time(), timezone.utc) + timedelta(days=1)
        if (datetime.fromisoformat(r["available"]) != end
                or datetime.fromisoformat(r["decision"]) != end + timedelta(minutes=15)):
            raise ValueError("Wrong decision time")
        for field, offset in (("entry", 1), ("late_entry", 2), ("exit", 8), ("late_exit", 9)):
            if datetime.fromisoformat(r[field]) != end + timedelta(days=offset, microseconds=-1):
                raise ValueError("Changed horizon")
        order = sorted(SYMBOLS, key=lambda a: digest(f"91/{day}/{a}"))
        if set(r["p"]) != {"coin", "momentum"} | {a for j, a in jobs() if j == i}:
            raise ValueError("Wrong set of arms")
        if set(r["p"]["coin"].values()) != {0.5} or not set(r["p"]["momentum"].values()) <= {0.45, 0.55}:
            raise ValueError("Unexpected baseline")
        for j, arm in jobs():
            if j != i:
                continue
            rec = receipt["ballots"][f"{i:02d}-{arm}"]
            check_vote(rec["p"])
            if {a: rec["p"][k] for k, a in zip(KEYS, order, strict=True)} != r["p"][arm]:
                raise ValueError("Disagreement between blinded and named forecasts")
        if "reverse" in r["p"]:
            for a in SYMBOLS:
                normal, reverse = r["p"]["review"][a], r["p"]["reverse"][a]
                changes.append(abs(normal - reverse))
                flips += (normal >= panel["threshold"]) != (reverse >= panel["threshold"])
    report["repeat"] = dict(n=len(changes), mean_absolute_change=statistics.mean(changes), flips=flips)
    report["sha256"] = digest(json.dumps(receipt, sort_keys=True, allow_nan=False))
    return report


def verify(base=None):
    records = json.loads(RECEIPT.read_bytes())
    if base and records != seal(base, records):
        raise ValueError("Raw files disagree with derived results")
    report = score(records)
    expected = json.loads(RESULTS.read_bytes())
    if report != expected:
        raise ValueError("C91 replay mismatch")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for act in ("download", "ballot", "score", "audit"):
        cmd = sub.add_parser(act)
        cmd.add_argument("work", type=Path)
    sub.add_parser("verify")
    opt = parser.parse_args()
    if opt.action == "download":
        download(opt.work)
    elif opt.action == "ballot":
        predict(opt.work)
    elif opt.action == "score":
        records = seal(opt.work, json.loads((opt.work / "votes.json").read_bytes()))
        report = score(records)
        save(opt.work / RECEIPT.name, records)
        save(opt.work / RESULTS.name, report)
        print(json.dumps(report, indent=2))
    else:
        print(json.dumps(verify(getattr(opt, "work", None))["paired_brier"], indent=2))


if __name__ == "__main__":
    main()
