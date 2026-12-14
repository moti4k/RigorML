"""Budgeted, independent Codex sessions. Every response is advisory, never an evaluator."""
import json
from pathlib import Path
from time import monotonic

from ..idea_memory import fingerprint
from ..lab_agents import codex

STUDIES = {
    "study-forest": ("https://link.springer.com/article/10.1007/s10994-006-6226-1",
                     "Random thresholds diversify trees. Rare patterns can be diluted."),
    "study-word": ("https://aclanthology.org/P12-2018/",
                   "Bigrams encode local polarity. Sparsity can dominate on short texts."),
    "study-char": ("https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction",
                   "Subwords share spelling. Character features can encode provenance."),
    "study-kernel": ("https://papers.nips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html",
                     "Finite random features approximate stationary similarity. Distances can concentrate."),
    "forecast": ("https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html",
                 "Earlier observed covariates only. Drifting phase and reporting delays break transfer."),
    "waveform": ("https://numpy.org/doc/stable/reference/generated/numpy.fft.rfft.html",
                 "Spectrum removes absolute phase. Event position may carry the label."),
    "image": ("https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_hog.html",
              "Orientation reveals edges. The local proxy omits histogram blocks."),
    "ranking": ("https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html",
                "Relative position requires complete slates and can overfit candidate construction."),
}
INSTRUCTIONS = {
    "direct": "Choose one first model change with the best expected gain.",
    "mathematician": "Choose one mechanism from the residual diagnostics. Identify a falsifiable implication.",
    "researcher": "Choose a study intervention based on applicability. Name a transfer risk.",
    "inventor": "Choose a different representation via a physical or biological analogy. Identify when it fails.",
    "skeptic": "Select the nomination with the highest risk of selection bias or failed transfer. State the risk.",
    "engineer": "Order the tests by selecting the first nomination to implement. Consider the objection and cost.",
}
BRANCHES = dict(mathematician="error", researcher="study", inventor="invent")


def studies(packet):
    return {k: STUDIES.get(k, STUDIES.get(packet["domain"])) for k in packet["menu"] if k.startswith("study-")}


def request(packet, role, previous):
    menu = {k: v for k, v in packet["menu"].items()
            if role not in BRANCHES or k.startswith(BRANCHES[role]+"-")}
    menu.pop("transfer-specialist", None)
    if role in ("skeptic", "engineer"):
        props = [previous[r] for r in BRANCHES]
        menu = {row["id"]: menu[row["id"]] for row in props}
    data = {**packet, "menu": menu}
    if role != "researcher":
        data.pop("library", None)
    if role == "researcher":
        data["sources"] = studies(packet)
    if role in ("skeptic", "engineer"):
        data["claims"] = props
    if role == "engineer":
        data["risk"] = previous["skeptic"]
    if not menu:
        raise ValueError(f"No valid choices for {role}")
    return data


def council(packets, *, model=None, direct=False, effort="low", trace=None, deadline=None):
    """Batches share only anonymous discovery profiles. Branches never see each other before review."""
    if not 1 <= len(packets) <= 8:
        raise ValueError("Provide 1 to 8 cases")
    results = [{} for _ in packets]
    receipts = []
    for role in (["direct"] if direct else [*BRANCHES, "skeptic", "engineer"]):
        cases = {f"x{i}": request(p, role, results[i]) for i, p in enumerate(packets)}
        menus = {k: list(v["menu"]) for k, v in cases.items()}
        fields = [v for k in menus for v in [k, k+"_reason"]]
        prompt = ("Independent tasks. Pick one menu ID per x field, plus a reason under 24 words per x_reason. "
                  "Scores are search-fold summaries. Lower is better except accuracy or ndcg10. "
                  "No target examples or holdout results are available. "+INSTRUCTIONS[role])
        bind = fingerprint([prompt, cases, model, effort])
        dest = Path(trace)/(role+"-"+bind+".json") if trace else None
        if dest and dest.exists():
            answer, cost = json.loads(dest.read_text())
        else:
            remaining = 120 if deadline is None else int(min(120, deadline-monotonic()))
            if remaining < 1:
                raise TimeoutError("Proposal allocation exhausted")
            answer, cost = codex(cases, prompt, fields, model=model, effort=effort, timeout=remaining, menus=menus)
            if dest:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("x") as f:
                    json.dump([answer, cost], f)
        receipts.append(dict(role=role, binding=bind, **cost))
        for i, k in enumerate(menus):
            if answer[k] not in menus[k]:
                raise ValueError("Invalid nomination")
            results[i][role] = dict(id=answer[k], reason=answer[k+"_reason"][:500])
    return results, receipts
