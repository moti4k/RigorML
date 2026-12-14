"""A second, matched evaluation on different tasks after observing the first result."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import priority_trial as base
from priority_ballots import batch, read
from ml_system.idea_portfolio import recommend

ROOT = Path(__file__).with_name("challenge")
STUDY = json.loads((ROOT / "protocol.json").read_text())
NAMES = STUDY["evaluation"]
if set(NAMES) & set(base.CONFIG["sources"]) or len(set(NAMES)) != 16:
    raise ValueError("Repeated tasks")

GRAMMAR = {
    "format": "learner/transform/weight/parameter | short testable rationale",
    "learner and parameter": {
        "logistic": "C in 0.1,1,10", "linearSVC": "linear kernel SVC C in 1,100,10000",
        "rbf": "RBF SVC gamma=scale C in 1,3,10,100", "knn": "distance weighted k in 3,7,15 (plain only)",
        "forest": "192 trees, min_samples_leaf in 1,2,5", "extra": "192 trees, min_samples_leaf in 1,2,5",
        "boost": "80 iterations, L2=1, max_leaf_nodes in 7,15,31",
        "shrink": "LDA with auto shrinkage, enter 1"
    },
    "transform": "none, scale (standard), unit (row L2), power (Yeo Johnson), quantile (Gaussian), onehot (<=12 distinct)",
    "weight": "plain or balanced (LDA uses uniform priors), SVC uses predict_proba",
}


def get(name):
    return json.loads((ROOT / (name+".json")).read_text())


def packet(arm, offset):
    cases = {f"case{i+1:02d}": n for i, n in enumerate(NAMES[offset:offset+4])}
    profiles = get("profiles")
    p = {"profiles": {key: profiles[n] for key, n in cases.items()}, "grammar": GRAMMAR}
    request = ("Construct one recipe independently per case for held-out balanced accuracy. Numeric independent rows. "
               "Profiles from training only. n=rows, p=features, low_cardinality=fraction of columns with <=12 values. "
               "Median imputation then one transform and learner. Predict by averaged probabilities from two fit seeds. "
               "Use the exact grammar with four /-separated tokens, then | and one brief public rationale. "
               "No code, alternatives or private reasoning. ")
    if arm != "solo":
        bank = batch("observations", 0)[0]
        p.update(past=bank["past"], references=bank["options"])
        request += ("Other datasets show measured percentage point differences and paired 95% half widths vs linear, "
                    "listed in references order. Design any allowed combination. ")
        if arm == "guided":
            p["order"] = {k: recommend(profiles[n]) for k, n in cases.items()}
            request += "Reference priority is advisory. You may override it."
    return p, request, cases


def prepare(raw):
    base.CONFIG["sources"].update(STUDY["sources"])
    base.save(ROOT / "profiles.json", {n: base.profile(*base.split(n, raw)[:2]) for n in NAMES})


def collect():
    from ml_system.lab_agents import codex
    for start in range(0, 16, 4):
        for arm in STUDY["arms"]:
            path = ROOT / f"{arm}-{start//4+1}.json"
            if path.exists():
                continue
            p, prompt, cases = packet(arm, start)
            ans, audit = codex(p, prompt, list(cases), model="gpt-6.3-astra", effort="medium", timeout=240)
            base.save(path, {"answer": ans, "audit": audit})
            print(path.name, audit["seconds"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "profiles":
        prepare(Path(sys.argv[2]))
    elif sys.argv[1] == "collect":
        collect()
    else:
        raise ValueError(sys.argv[1])
