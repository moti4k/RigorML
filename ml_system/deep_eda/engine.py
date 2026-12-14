"""Audit a frozen development policy, retaining negative trials and the original model."""
from dataclasses import asdict
import warnings

from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from .checks import error_profile, held_tests, interval, lower_gain, region_stats
from .design import Design, digest
from .encoding import Encoding, losses, oof, predict, relative_gain, score
from .search import Blocks, Term, screen
from .signals import describe, shift
from ..idea_memory import fingerprint


def _proposal(title, fields, kind, body=None):
    changes = {
        "interaction": "Add the joint cell block against the same learner with both marginal blocks. Remove each field in turn.",
        "lag": "Append the indicated earlier event and its availability flag within each series. Replay every prefix.",
        "curve": "Add the training quantile bins and a quadratic term, then test each separately.",
        "missing": "Keep the original imputation fixed and add a single missingness indicator.",
        "regime": "Fit three clusters on training predictors. Compare the shared model with and without cluster intercepts.",
        "slice": "Compare the original with one specialist trained inside each fit fold. Freeze routing before evaluation.",
        "proxy": "Verify source availability and timestamps. Repeat the reference without suspect fields on an independent split.",
        "shift": "Compare with and without the shifting input on the same later periods or held groups.",
        "period": "Test paired sine and cosine terms at the observed period on later forecast origins. Discard unstable phase.",
        "geometry": "Compare the fixed model to one using a fold-fitted projection at the effective dimension.",
    }
    details = body or f"Development residual screen on {', '.join(fields) or 'the numeric subspace'}."
    return dict(method="eda-"+kind+"-"+fingerprint([title, fields])[:12], title=title[:450],
                text=details[:1700], test=changes[kind]+" Reject if the primary metric fails to improve or major slices regress.",
                stage="validation" if kind in ("proxy", "slice", "shift") else "features",
                risk="Selection bias, drift and unavailable inputs. Use new evaluation units.")


def proposals(r):
    items = []

    def add(title, keys, kind, body=None):
        items.append(_proposal(title, keys, kind, body))

    if r["quarantine"]:
        fields = list(r["quarantine"])
        add("Review quarantined fields", fields, "proxy", "Check "+", ".join(fields)+" before using them.")
    for row in r["errors"]["slices"]:
        if row["repeated_on_check"]:
            add(row["rule"], row["fields"], "slice",
                f"Elevated development loss on {row['rule']}. The check covers {row['check']['rows']} rows.")
    for row in r["terms"]:
        note = row.get("check_gain")
        explanation = ("Observed dependence. No challenger was fitted." if note is None else
                       f"Check loss reduction {note:+.2%}. This is a development comparison.")
        add(row["title"], row["fields"], row["kind"], explanation+" "+row["title"])
    for row in r["check_shift"][:2]:
        if row["total_variation"] >= .2:
            add("Shift in "+row["field"], [row["field"]], "shift")
    geo, clock = r["profile"]["geometry"], r["profile"]["time"]
    if geo and geo["effective_rank"] < .6*len(geo["columns"]):
        add("Check redundant directions", geo["columns"], "geometry",
            f"Effective rank {geo['effective_rank']:.1f} across {len(geo['columns'])} numeric inputs.")
    if clock and clock["spectrum"] and clock["spectrum"][0]["share"] > .15:
        add("Check a repeating target pattern", [], "period",
            f"The largest spectral component spans {clock['spectrum'][0]['period']:.2f} observed ticks.")
    return items


def _public_test(index, raw, adjusted):
    return dict(p=raw[index], holm_p=adjusted[index],
                passes=adjusted[index] is not None and adjusted[index] <= .05)


def _screen(d, external):
    fit_enc = Encoding(d, d.search)
    profile, clusters = describe(d, fit_enc)
    blocks = Blocks(d, fit_enc, clusters)
    if external is None:
        search_pred, excluded = oof(d)
    else:
        search_pred, excluded = external[d.val], {}
    search_loss = losses(d, d.val, search_pred)
    picks, regions = screen(d, blocks, profile, search_pred, search_loss)
    result = dict(schema="superml.eda/1", scope="development_only", contract=asdict(d.spec),
                  metric=d.spec.measure, rows=len(d.x), layout=d.roles, profile=profile,
                  reference=("external" if external is not None else "logistic" if d.width > 1 else "ridge"),
                  quarantine=fit_enc.quarantine, quarantine_fold_counts=excluded, terms=[],
                  errors=dict(search=error_profile(d, d.val, search_pred, search_loss), slices=[]))
    result["search_sha256"] = fingerprint([result, [(term.signature(), stats) for term, stats in picks],
                                            [description for description, _ in regions]])
    return result, blocks, picks, regions, search_pred, search_loss


def _select(d, r, blocks, picks, reference, raw, adjusted, external):
    candidates = []
    count = 0 if external else len(picks)+sum(t.kind == "interaction" for t, _ in picks)
    r["gate"] = dict(contrasts=count, check_lower_quantile=.05/count if count else None,
                     minimum_relative_gain=d.spec.margin, resamples=1000 if count else 0)
    for i, (term, stats) in enumerate(picks):
        row = dict(**term.signature(), **stats, association=_public_test(i, raw, adjusted))
        r["terms"].append(row)
        if external:
            continue
        after = predict(d, blocks.enc, d.search, d.check, blocks.matrix(term))
        loss = losses(d, d.check, after)
        gain = relative_gain(d, reference, loss)
        lower = lower_gain(d, reference, loss, count)
        row.update(check_score=score(d, loss), check_gain=gain, lower_gain=lower,
                   eligible=gain is not None and gain > d.spec.margin and lower is not None and lower > 0)
        if term.kind == "interaction":
            simple = predict(d, blocks.enc, d.search, d.check, blocks.matrix(term, additive=True))
            base = losses(d, d.check, simple)
            added = relative_gain(d, base, loss)
            add_lower = lower_gain(d, base, loss, count)
            row.update(additive_score=score(d, base), gain_over_additive=added, additive_lower_gain=add_lower,
                       eligible=row["eligible"] and added is not None and added > d.spec.margin
                       and add_lower is not None and add_lower > 0)
        candidates.append((i, float(loss.mean())))
    if not candidates:
        return None
    valid = [item for item in candidates if r["terms"][item[0]]["eligible"]]
    return min(valid or candidates, key=lambda x: x[1])[0]


def _ablate(d, blocks, term, reference):
    """Explain a frozen choice on check only. Never feed these post-selection contrasts to the chooser."""
    fields = blocks.enc.fields
    parts = []
    if term.kind == "curve":
        k = term.keys[0]
        matrix = blocks.matrix(term)
        parts = [("bins only", matrix[:, :-1]), ("quadratic only", matrix[:, -1:])]
        if fields[k].missing[d.search].any():
            parts.append(("missing indicator only", blocks.matrix(Term("missing", (k,)))))
    elif term.kind == "interaction" and all(fields[k].numeric for k in term.keys):
        matrix = blocks.matrix(term)
        n = blocks.matrix(term, additive=True).shape[1]
        parts = [("marginal bins + joint bins", matrix[:, :-1]),
                 ("marginal bins + product", matrix[:, [*range(n), matrix.shape[1]-1]])]
    out = []
    for label, x in parts:
        pred = predict(d, blocks.enc, d.search, d.check, x)
        loss = losses(d, d.check, pred)
        out.append(dict(component=label, check_score=score(d, loss),
                        gain_vs_reference=relative_gain(d, reference, loss)))
    return out


def _run(d, external, policy):
    if policy not in ("guarded", "explore"):
        raise ValueError("Choose guarded or explore")
    if external is not None and policy != "guarded":
        raise ValueError("External predictions are diagnostic only")
    r, blocks, picks, regions, search_pred, search_loss = _screen(d, external)
    check_pred = external[d.check] if external is not None else predict(d, blocks.enc, d.search, d.check)
    check_loss = losses(d, d.check, check_pred)
    r["errors"]["check"] = error_profile(d, d.check, check_pred, check_loss)
    r["check_shift"] = shift(d, blocks.enc, d.check)
    raw, adj, family = held_tests(d, blocks, picks, regions, check_loss)
    r["family"] = family
    for i, (rule, mask) in enumerate(regions):
        row = dict(rule, test=_public_test(i+len(picks), raw, adj))
        for phase, ix, loss, pred in [("search", d.val, search_loss, search_pred),
                                      ("check", d.check, check_loss, check_pred)]:
            row[phase] = region_stats(mask[ix], loss, pred-d.response[ix])
        row["repeated_on_check"] = all((row[k]["excess"] or 0.) > 0 for k in ("search", "check"))
        r["errors"]["slices"].append(row)
    index = _select(d, r, blocks, picks, check_loss, raw, adj, external is not None)
    r["policy"] = policy if external is None else "diagnose"
    if policy == "explore":
        # The pre-registered margin-only arm. Retain uncertainty estimates in the report.
        for term in r["terms"]:
            term["eligible"] = ((term["check_gain"] or 0.) > d.spec.margin
                                and (term.get("gain_over_additive", 1.) or 0.) > d.spec.margin)
        valid = [i for i, t in enumerate(r["terms"]) if t["eligible"]]
        if valid:
            index = max(valid, key=lambda i: r["terms"][i]["check_gain"])
    picked = r["terms"][index] if index is not None else None
    accepted = bool(picked and picked["eligible"])
    r["decision"] = dict(index=index, accept=accepted, action="diagnose" if external is not None else
                         "challenge" if accepted else "keep", check_control=score(d, check_loss))
    r["proposals"] = proposals(r)
    # This receipt covers everything used to choose, before any audit score or feature summary is read.
    r["selection_sha256"] = fingerprint(r)
    audit_pred = external[d.audit] if external is not None else predict(d, blocks.enc, d.search, d.audit)
    audit_loss = losses(d, d.audit, audit_pred)
    r["errors"]["audit"] = error_profile(d, d.audit, audit_pred, audit_loss)
    r["audit_shift"] = shift(d, blocks.enc, d.audit)
    audit = dict(control=score(d, audit_loss), policy=score(d, audit_loss), relative_gain=0.)
    r["audit"] = audit
    if picked:
        term = picks[index][0]
        attempt = predict(d, blocks.enc, d.search, d.audit, blocks.matrix(term))
        attempt_loss = losses(d, d.audit, attempt)
        gain = relative_gain(d, audit_loss, attempt_loss)
        audit.update(attempt=score(d, attempt_loss), attempt_relative_gain=gain,
                     attempt_difference_interval=interval(d, audit_loss, attempt_loss))
        if accepted:
            audit.update(policy=audit["attempt"], relative_gain=gain)
        if term.kind == "interaction":
            simple = predict(d, blocks.enc, d.search, d.audit, blocks.matrix(term, additive=True))
            add_loss = losses(d, d.audit, simple)
            audit.update(additive=score(d, add_loss), gain_over_additive=relative_gain(d, add_loss, attempt_loss))
    masks = {}
    for i, ((_, mask), row) in enumerate(zip(regions, r["errors"]["slices"])):
        row["audit"] = region_stats(mask[d.audit], audit_loss, audit_pred-d.response[d.audit])
        row["repeated_on_audit"] = row["repeated_on_check"] and (row["audit"]["excess"] or 0.) > 0
        masks[f"slice_{i+1}"] = mask
    r["component_checks"] = _ablate(d, blocks, picks[index][0], check_loss) if accepted else []
    r["input_sha256"] = d.fingerprint
    return r, masks


def analyze(data, spec, predictions=None, *, include_members=False, policy="guarded"):
    """Analyze the supplied development table. Never pass final test or production labels."""
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        d = Design(data, spec)
        external = d.align(predictions) if predictions is not None else None
        try:
            r, masks = _run(d, external, policy)
        except ConvergenceWarning as exc:
            raise ValueError("Reference did not converge. Inspect scale and redundant columns.") from exc
    if external is not None:
        r["prediction_sha256"] = digest(predictions)
    if include_members:
        rows = d.layout().iloc[d.held][["position", "phase", "fold"]].copy()
        for key, mask in masks.items():
            rows[key] = mask[d.held].astype(int)
        return r, rows
    return r
