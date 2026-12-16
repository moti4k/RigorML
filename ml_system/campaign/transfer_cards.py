"""Measured controls for confidence, compute reuse and repeated data sources."""
from pathlib import Path

from . import ideas
from .research_index import read

RECORD = Path(__file__).resolve().parents[2]/"benchmarks/campaign/reports/context-c83.json"


def relevant(card, query, exclude):
    if set(exclude).intersection(card["sources"]):
        return False
    tokens = ideas.terms(query)
    matches = tokens.intersection(ideas.terms(card["terms"]))
    if card["study"] in {"C80", "C81"} and {"log", "loss"} <= tokens:
        return card["candidate"] != "shared"
    if card["study"] in {"C82", "C83"} and any(t.startswith(("дубликат", "страниц")) for t in tokens):
        return True
    generic = {"documents", "model", "loss", "log", "data", "training", "reuse", "validation", "score", "input",
               "text", "raw", "image", "train", "groups", "прогноз", "данные", "группы", "risk", "риск", "tail", "template", "cnn", "валидация"}
    return bool(matches - generic or len(matches) >= 2)


def build():
    from benchmarks.campaign import followups as f
    from .trial_lookup import anchor, artifact

    stats = f.build()
    trials = []
    retests = read(f.C80)["cases"]
    sources = [case["task"] for case in retests.values()]
    classification = ("log loss logloss nll calibration calibrated probability probabilities temperature "
                      "multiclass confidence классификация калибровка вероятности уверенность")
    documents = ("documents denoising cnn page templates duplicates leakage repeated groups validation "
                 "документы шум шаблоны страницы дубликаты утечка валидация")
    requires = ["supervised-classification", "class-probabilities"]

    def add(study, key, terms, control, candidate, inputs, source, paths, fn, observations,
            metric, mechanism, scope, decision, conflicts=()):
        trials.append(dict(id=study+"-"+key, study=study, topic="trial:"+key, terms=terms,
                           control=control, candidate=candidate, requires=inputs, sources=source,
                           conflicts=list(conflicts), evidence=[artifact(p) for p in paths],
                           code=[anchor(*fn)], metric=metric, mechanism=mechanism, scope=scope,
                           observations=observations, decision=decision))

    for arm, mechanism, scope in [
        ("scaled-linear", "Estimate one positive temperature separately from estimator and selection rows.",
         "Log loss fell on both reused panels. Only Spooky had a positive lower bound. Accuracy was unchanged."),
        ("selected", "Select one calibrated or raw learner, or a calibrated blend, on a separate fold.",
         "All Spooky choices improved. On Leaf one confident error outweighed a gain in accuracy.")]:
        add("C80", arm, classification, "linear", arm, requires, sources, [f.C80],
            ("ml_system/probability.py", "scale" if arm == "scaled-linear" else "decide"),
            {k: v["reduction_vs_linear"][arm] for k, v in retests.items()}, "log_loss",
            mechanism, scope, "test_only" if arm == "scaled-linear" else "failed_transfer_gate",
            ["time-order"])
    add("C80", "refit", "deterministic refit cache caching reuse повторное кэш переобучение",
        "independent", "shared", ["deterministic-full-fit"], sources, [f.C80],
        ("ml_system/classify.py", "fit"), stats["C80"]["estimator_fits"], "estimator fits",
        "Share deterministic full refits after independent development choices.",
        "24 to 16 fits with 36 identical exports. Never share across different fit rows or stochastic fits.",
        "conditional", ["stochastic-full-fit"])
    transfer = read(f.C81)["cases"]
    derived = sources + list(transfer) + ["20-newsgroups", "dry-bean", "trec-6"]
    add("C81", "mean", classification, "linear", "mean", requires, derived, [f.C81],
        ("ml_system/probability_guard.py", "alternatives"),
        {k: v["scores"]["mean"]["vs_linear"] for k, v in transfer.items()}, "log_loss",
        "Average three independently selected probability vectors. Test against raw logistic.",
        "Five lower losses and one tie. Descriptive comparison. Two news panels share a corpus.",
        "test_only", ["time-order"])
    add("C81", "floor", classification+" guard tail excess risk защита риск", "mean", "guarded",
        ["class-probabilities", "baseline-probabilities"], derived, [f.C81],
        ("ml_system/probability_guard.py", "guard"),
        {k: v["guard_gain"]["mean"] for k, v in transfer.items()}, "log_loss",
        "Floor each class at half the baseline probability and redistribute the rest proportionally.",
        "Caps excess log loss at ln(2) against the baseline. It cost mean performance on five tasks.",
        "tail_constraint_only")
    doc = read(f.C82)
    runs = doc["frozen"]["decisions"]
    base = [doc["task"]]
    add("C82", "overlap", documents, "row", "group", ["repeated-templates"], base, [f.C82],
        ("benchmarks/campaign/documents_trial.py", "nearest"),
        {k: v["diagnostics"] for k, v in runs.items()}, "RMSE",
        "Check whether a nearest neighbor can recognize a template across partitions.",
        "Training-only diagnostic. Random splits gave zero error twice. Grouped splits exceeded 0.29.",
        "diagnostic")
    add("C82", "illumination", documents, "raw", "context", ["grayscale-input"], base, [f.C82],
        ("ml_system/document_regression.py", "inputs"), {k: v["rmse"] for k, v in runs.items()}, "RMSE",
        "Add an estimate of local paper intensity to a small residual CNN.",
        "The extra channel increased validation RMSE in all three grouped splits.", "negative")
    add("C83", "pages", documents, "local", "raw", ["grayscale-input", "repeated-templates"], base,
        [f.C82, f.C83], ("benchmarks/campaign/documents_oof.py", "partition"), stats["C83"], "RMSE",
        "Keep all variants of a page together and predict each held page with a fresh local CNN.",
        "Five grouped folds improved on the analytic correction. The same collection informed development.",
        "within_collection")
    return dict(version=1, gain="positive means improvement", trials=trials)
