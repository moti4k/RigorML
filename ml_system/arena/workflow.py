"""One workflow for a local control, an independent research slate, paired retraining and sealed scoring."""
import json
from pathlib import Path
from subprocess import TimeoutExpired
from time import monotonic

import numpy as np
import pandas as pd

from ..deep_eda.design import Design
from ..idea_memory import ledger
from . import budget as depth
from .agents import council, studies
from .bundle import contract, forecast, implementation, load, replay, sha, supplied, write
from .decision import Bank, SHARES, grade, run
from .discovery import start


def search_library(state, excluded):
    """Retrieve by error shape, task and admissible split. No columns, identities or label values."""
    from ..semantic import retrieve
    p = state["packet"]
    keys = [k.split("-", 1)[1] for k in p["menu"] if k.startswith("error-")]
    query = " ".join([p["domain"], p["split"], p["metric"], p["parent"], "out of fold residual",
                      "concentrated tail errors" if p["traits"]["concentration"] > .5 else "distributed error",
                      "low rank correlated features" if p["traits"]["effective_rank"] < .4 else "high dimension",
                      *keys])
    hits = retrieve(query, profile={"time": p["split"] == "time", "group": p["split"] == "group",
                                    "task": p["domain"], "metric": p["metric"]},
                    exclude=[state["family"], *excluded], limit=5)
    return dict(query=query, matches=[{k: row[k] for k in ("id", "mechanism", "source", "scope", "missing")}
                                      for row in hits])


def freeze(root, csv, cfg, *, policy="adaptive", gate="guarded", memory=None, library=False, model=None, transfer=False,
           effort="card", fit_workers=1):
    before = monotonic()
    spec = contract(cfg)
    cap, budget = cfg["trials"], cfg["seconds"]
    if (not depth.valid_limits(budget, cap) or gate not in ("guarded", "stable", "open")):
        raise ValueError("Check time in seconds, number of proposals and gate")
    if policy in ("panel", "direct") and cap == 0:
        raise ValueError("Hosted runs need at least one proposal")
    if type(cfg.get("specialist", False)) is not bool or (cfg.get("specialist") and (cap < 1 or policy == "strong")):
        raise ValueError("Reserve a final trial for the requested specialist")
    if transfer and not memory:
        raise ValueError("Experimental transfer needs a development ledger")
    plan = depth.allocation(cfg, policy, effort, fit_workers)
    history, head = ledger(memory) if memory else ([], None)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    data = pd.read_csv(csv)
    d = Design(data, spec)
    control = supplied(d, cfg.get("control"))
    state = start(d, cfg["domain"], period=cfg.get("period", 12), family=cfg["family"],
                  control=control, history=history, specialist=cfg.get("specialist", False), deadline=before+budget*SHARES["start"])
    research = search_library(state, cfg.get("exclude", [])) if library else None
    if research:
        state["packet"]["library"] = research
    proposals = dict(profile=state["packet"], sources=studies(state["packet"]),
                     candidates=state["proposals_sha256"], discovery=state["discovery"],
                     quarantine=state["quarantine"], costs=state["costs"], memory=state["memory"],
                     family=state["family"], history_head=head)
    proposals["transfer_active"] = bool(transfer and policy in ("adaptive", "uniform"))
    proposals["effort"] = plan
    write(root/"proposals.json", proposals)
    if not proposals["transfer_active"]:
        state["memory"] = {}
    nominations, costs, reason = {}, [], None
    active = policy
    host = monotonic()
    if policy in ("panel", "direct"):
        try:
            answers, costs = council([state["packet"]], model=model, direct=policy == "direct",
                                     trace=root/"sessions", deadline=before+budget*.60)
            nominations = answers[0]
        except (TimeoutExpired, TimeoutError, FileNotFoundError, ValueError, OSError) as exc:
            # Preserve the local portfolio, record any completed calls and never relabel fallback as hosted.
            active, reason = "strong", type(exc).__name__+": "+str(exc)[:300]
            costs = [json.loads(p.read_text())[1] for p in (root/"sessions").glob("*.json")]
    write(root/"nominations.json", dict(requested=policy, active=active, nominations=nominations,
                                         receipts=costs, fallback_reason=reason))
    bank = Bank(d, state, control)
    result, outputs = run(bank, policy=active, trials=plan["ordinary"], quality=bool(plan["quality_trials"]), nominations=nominations, purpose=cfg.get("purpose", "production"),
                          guard={"guarded": True, "open": False, "stable": "stable"}[gate],
                          budget=budget, until=before+budget, overhead=monotonic()-host)
    result["effort"] = dict(**plan, status="standard")
    if plan["quality_trials"]:
        from .effort import extend
        extend(bank, result, outputs, before)
    preds = {k: v[-len(d.audit):] for k, v in outputs.items()}
    if cfg.get("save_query"):
        with (root/"selected.npy").open("xb") as f:
            np.save(f, outputs["selected"], allow_pickle=False)
    with (root/"forecasts.npz").open("xb") as f:
        np.savez_compressed(f, **preds)
    # Verify a cold refit before consuming evaluation labels. Keep the starter as a separate fallback.
    for name in ("selected", "backup", "strong"):
        label = "recipes" if name == "selected" else name+"_recipes"
        out = forecast(d, data, cfg, result[label], control=control)
        if not np.allclose(out, preds[name], rtol=1e-7, atol=1e-8):
            raise ValueError(f"{name} cannot be reproduced")
    elapsed = monotonic()-before
    detail = dict(schema="superml.arena/1", config=cfg, source=implementation(), dataset=d.fingerprint,
                  layout=d.roles, labels=d.labels.tolist() if d.width > 1 else None,
                  gate=gate, requested=policy, fallback_reason=reason, elapsed_seconds=elapsed, over_budget=elapsed > budget,
                  decision=result, artifacts={k: sha(root/k) for k in ["forecasts.npz", "proposals.json", "nominations.json"]})
    write(root/"decision.json", detail)
    return sha(root/"decision.json")


def audit(root, csv, expect):
    row, d, outputs = replay(root, csv, expect)
    domain = row["config"]["domain"]
    with np.load(root/"forecasts.npz", allow_pickle=False) as archive:
        frozen = {k: archive[k] for k in archive.files}
    result = grade(d, domain, frozen)
    from .models import evaluate
    from .discovery import value
    y = evaluate(d, domain, d.audit, frozen["selected"])
    b = evaluate(d, domain, d.audit, frozen["strong"])
    parts = np.array_split(np.unique(d.units[d.audit]), 3)
    result["unit_slices"] = []
    for i, block in enumerate(parts):
        take = np.isin(d.units[d.audit], block)
        if domain == "ranking":
            first, final = [evaluate(d, domain, d.audit[take], frozen[k][take]) for k in ("strong", "selected")]
        else:
            first, final = b[take], y[take]
        result["unit_slices"].append(dict(index=i, units=len(block), strong=value(d, domain, first),
                                          selected=value(d, domain, final)))
    result.update(receipt=expect, task=row["config"]["goal"], metric="ndcg10" if domain == "ranking" else d.spec.measure,
                  changed_predictions=int(np.any(~np.isclose(outputs["selected"], outputs["strong"],
                                                            rtol=1e-7, atol=1e-8), axis=1).sum()),
                  selected=row["decision"]["chosen"], strong=row["decision"]["strong"],
                  seconds=row["elapsed_seconds"], over_budget=row["over_budget"],
                  policy=row["decision"]["policy"], fallback_reason=row["fallback_reason"])
    for trial in row["decision"]["trials"]:
        name = trial["id"]
        row["decision"]["proposals"][name].update(audit_score=result["scores"][name], parent=trial["parent"])
    result["funnel"] = row["decision"]["proposals"]
    if (root/"audit.json").exists():
        if json.loads((root/"audit.json").read_text()) != result:
            raise ValueError("Audit differs from the original")
    else:
        write(root/"audit.json", result)
    from ..deep_eda.view import compose
    markup = compose(Path(__file__).with_name("report.html"),
                     dict(result=result, decision=row["decision"], config=row["config"]))
    html = root/"report.html"
    if html.exists():
        if html.read_text(encoding="utf-8") != markup:
            raise ValueError("Audit view changed")
    else:
        with html.open("x", encoding="utf-8") as f:
            f.write(markup)
    return result


def remember(root, csv, expect, path):
    row, _, _ = load(root, csv, expect)
    comparisons = row["decision"]["comparisons"]
    if not comparisons:
        raise ValueError("No paired comparisons with an uncertainty estimate")
    observations, head = ledger(path, append=comparisons)
    return dict(added=len(comparisons), total=len(observations), head=head)
