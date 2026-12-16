"""A short decision record with explicit denominators and evidence boundaries."""

import json
import re


def text(s):
    return re.sub(r"([<>\[\]#\x60*_|\\])", r"\\\1", " ".join(str(s).split()))


def render(root, card, choice, result):
    audit = result["audit"]
    rows = [
        "# " + text(card["goal"]),
        "",
        text(card["unit"]) + " · " + text(card["known_at"]),
        "",
        "## Decision",
        "",
        f"Selected **{text(choice['selected'])}** on the check split. "
        f"Check {result['check']:.7g} · held-out {result['score']:.7g} · {text(result['metric'])}.",
        f"Search took {choice['seconds']:.2f} s of {card['seconds']} s. Verification and reporting run separately.",
        "",
        text(card["failure_cost"]),
    ]
    if "effort" in choice:
        plan = choice["effort"]
        rows += ["", f"Search depth **{plan['mode']}** · {plan['proposals']} proposal limit · "
                 f"{plan['workers']} fold worker(s)."]
    if result["domain"] == "market":
        d = choice["detail"]
        c = card["contract"]
        if "windows" in d:
            windows = [str(w["sessions"]) for w in d["windows"] if w["trained"]]
            rows.append("Training histories in sessions · " + ", ".join(windows) + ".")
        if all("moves" in r for r in d["training"]):
            moves = sum(r["moves"] for r in d["training"])
            rows.append(f"Fit endpoints with a nonzero change · {moves} of {d['fit_rows']}. "
                        "A return to the starting midpoint counts as zero. Missing endpoints are excluded.")
        scheduled, history, n = (audit[k] for k in ("scheduled", "history", "matched"))
        rows += [
            "",
            "## Clock and costs",
            "",
            audit["inference"],
            f"{d['fit_rows']} training labels · {len(d['features'])} features · rank {d['feature_rank']}.",
            f"{scheduled} scheduled clocks · {scheduled-history} without history · {history-n} unresolved after prediction · {n} matched.",
            f"Mean bp per matched clock, equal weight per session. Entry {c['delay_ms']} ms, hold {c['horizon_ms']} ms, fee {c['fee_bps']} bp per side.",
            "",
            "| Rule | Check actions | Audit actions | Unknown actions | Mid | After spread | Net | Late net | High fee |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k, r in audit["scores"].items():
            nums = [
                f"{r[key]:.6g}"
                for key in ("midpoint_bps", "gross_bps", "net_bps", "late_net_bps", "stress_fee_bps")
            ]
            rows.append(
                "| "
                + " | ".join(
                    [k, str(d["development"][k]["actions"]), str(r["actions"]), str(r["unresolved"]), *nums]
                )
                + " |"
            )
        rows += [
            "",
            f"Highest check mean excluding flat was {d['challenger']} "
            f"with {d['development'][d['challenger']]['actions']} actions. "
            f"Highest check mean with at least {c['min_check_actions']} actions was {choice['supported'] or 'unavailable'}.",
            "Zero actions carry no evidence of an executable edge. The alternatives are diagnostics. Keep the frozen decision.",
            f"Stress delay {c['stress_ms']} ms or fee {c['stress_fee_bps']} bp per side, one change at a time.",
            "",
            "## Next independent check",
            "",
            "Collect receipt timestamps and matching trade prints. Compare delay sensitivity against the same no-action control on later sessions.",
        ]
    else:
        d = json.loads((root / "arena/decision.json").read_bytes())["decision"]
        scores = audit["scores"]
        rows += [
            "",
            f"Starter {text(d['strong'])} scored {scores['strong']:.7g}. Fallback scored {scores['backup']:.7g}.",
            f"Changed predictions on {audit['changed_predictions']} audit rows. See [paired audit](arena/report.html).",
            "",
            "## Development trials",
            "",
            "| Candidate | Parent | Check | Outcome |",
            "|---|---|---:|---|",
        ]
        extra = d.get("effort", {})
        if extra.get("quality_trials"):
            pair = extra.get("paired", {})
            score = format(pair["candidate"], ".6g") if pair else "—"
            rows.append(f"| OOF ensemble | {text(extra['incumbent'])} | {score} | {extra['status']} |")
        for t in d["trials"]:
            rows.append(
                f"| {text(t['id'])} | {text(t['parent'])} | {t['paired']['candidate']:.6g} | {'distinct' if t['different'] else 'duplicate'} |"
            )
        rows += [
            "",
            *([f"Quality search · {extra['fold_fits']} additional fold fits in {extra['extra_seconds']:.2f} s.", ""] if extra.get("quality_trials") else []),
            "## Next independent check",
            "",
            (
                "Lock a later evaluation period and repeat the same horizon with delayed covariate releases."
                if card["contract"]["split"] == "time"
                else "Reserve new independent units. Repeat the weakest development slice against the same starter."
            ),
        ]
    if review := result.get("data_review"):
        rows += [
            "",
            "## What additional data would change the decision?",
            "",
            "Planned before scoring. " + review["caveat"],
            "",
            "| Source | Inventory | Next action | Matched check |",
            "|---|---|---|---|",
        ]
        for item in review["proposals"]:
            action = item["action"]
            control = item["control"] if item["sample"] else "Excluded"
            cells = (item["role"], item["match"], action.replace("_", " "), control)
            rows.append("| " + " | ".join(map(text, cells)) + " |")
        if hypothesis := review["hypothesis"]:
            first = next(p for p in review["proposals"] if p["role"] == hypothesis["role"])
            rows += ["", "**First sample.** " + text(first["sample"])]
        rows += ["", review["permissions"]]
    rows += [
        "",
        "## Local reading list",
        "",
        "This list covers local retrieval after selection only. An unattended study records earlier research and public searches separately in its delivery report.",
    ]
    if not result["sources"]:
        rows.append("No additional sources in this step.")
    for ref in result["sources"]:
        title = text(ref["title"])
        link = (
            f"[{title}]({ref['url']})"
            if ref["url"].startswith("https://")
            else f"{title} · {text(ref['url'])}"
        )
        rows.extend(
            [
                "",
                f"- {ref['kind'].capitalize()} · {link} · {text(ref['mechanism'])}",
                "  - " + text(ref["evidence"]),
                "  - " + text(ref["control"]),
                "  - " + text(ref["reject"]),
            ]
        )
        if ref.get("pages"):
            rows.append("  - PDF pages " + ", ".join(map(str, ref["pages"])))
        if ref["missing"]:
            rows.append("  - Check availability of " + text(", ".join(ref["missing"])))
    rows.extend(
        [
            "",
            "[Research plan](plan.json) · [Full results](summary.json)",
            "",
            "Retain the decision SHA-256 separately.",
            "",
            result["receipt"],
            "",
        ]
    )
    return "\n".join(rows)
