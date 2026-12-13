"""Preserve an answer, compare mechanism graphs, then test one change on paired evaluation units."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile
from urllib.parse import urlsplit

import numpy as np

from .campaign.method_graph import IDENTIFIER, verify_graph
from .lab_agents import digest
from .semantic_catalog import exclusion_keys


def sha(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def required(item, *fields):
    for k in fields:
        if not isinstance(item.get(k),str) or not item[k].strip():
            raise ValueError(f"Missing {k}")


def identity(value):
    if not isinstance(value,str) or not IDENTIFIER.fullmatch(value):
        raise ValueError("Use lowercase method and family identifiers")
    return value


def check_graph(source, *, reference):
    # This layer supports non-top-ten reports and unverified leads. Keep the existing ranked
    # graph validator strict and use only its structure checks for these unranked records.
    slug = identity(source["family"])
    nodes = source["nodes"]
    ranked = reference and source.get("role") == "ranked_reference"
    if ranked:
        verify_graph(source)
        if slug != source["slug"]:
            raise ValueError("Mismatched archive lineage")
    else:
        verify_graph(dict(case=slug,slug=slug,nodes=nodes,role="superml_plan"))
    for n in nodes:
        if not isinstance(n["requires"],list):
            raise ValueError("Explicit dependency lists required")
        if reference:
            kind = n.get("evidence_kind")
            url = urlsplit(n["evidence"])
            if kind not in {"code","author_report","secondary"} or url.scheme != "https" or not url.hostname:
                raise ValueError("Unknown evidence type or missing public source")
            if kind == "code" and not ranked:
                import re
                if url.hostname != "github.com" or not re.search(r"/blob/[a-f0-9]{40}/.+#L[0-9]+(?:-L[0-9]+)?$",n["evidence"]):
                    raise ValueError("Code needs pinned GitHub lines")
    if reference:
        identity(source["id"])
        if source.get("rank") is not None:
            if type(source["rank"]) is not int or source["rank"] < 1:
                raise ValueError("Invalid reported rank")
            required(source,"rank_evidence")
            if urlsplit(source["rank_evidence"]).scheme != "https":
                raise ValueError("Missing placement reference")


def compare(own, sources):
    """Distinguish different inputs to a shared operator from a genuinely absent operator."""
    def signatures(graph):
        keys = {n["id"]:n["stage"]+"/"+n["method"] for n in graph["nodes"]}
        return {keys[n["id"]]:{keys[k] for k in n["requires"]} for n in graph["nodes"]}
    mine = signatures(own)
    report = []
    for source in sources:
        refs = signatures(source)
        report.append(dict(source=source["id"], shared=sorted(set(refs)&set(mine)),
                           absent_from_record=sorted(set(refs)-set(mine)),
                           unmentioned_by_source=sorted(set(mine)-set(refs)),
                           rewired={key:dict(own=sorted(mine[key]),reference=sorted(refs[key]))
                                    for key in sorted(set(mine)&set(refs)) if mine[key] != refs[key]}))
    return report


def lookup(state, trial):
    if trial not in state["trials"] or trial in state["results"]:
        raise ValueError("Use one pending registered trial")
    return state["trials"][trial]


def apply(state, kind, body):
    if kind == "seal":
        if state.get("own"):
            raise ValueError("Original already sealed")
        check_graph(body,reference=False)
        required(body,"metric","population","artifact","status")
        if body["status"] not in ("prior-exposure","declared-first-attempt"):
            raise ValueError("Declare exposure")
        if type(body["score"]) not in (int,float) or not math.isfinite(body["score"]):
            raise ValueError("Missing measured score")
        if not isinstance(body.get("lineage",[]),list):
            raise ValueError("Expected lineage list")
        for value in body.get("lineage",[]):
            identity(value)
        state["own"] = body
        return
    if not state.get("own"):
        raise ValueError("Seal a measured original first")
    if kind == "reveal":
        if state.get("sources") or not isinstance(body,list) or not body:
            raise ValueError("Reveal a single nonempty source set")
        for r in body:
            check_graph(r,reference=True)
            if r["family"] != state["own"]["family"]:
                raise ValueError("Compare the same task first")
        ranks = [r["rank"] for r in body if r.get("rank") is not None]
        if len(ranks) != len(set(ranks)):
            raise ValueError("Repeated entry rank")
        if len({r["id"] for r in body}) != len(body):
            raise ValueError("Repeated source")
        state["sources"] = body
        state["comparison"] = compare(state["own"],body)
        return
    if not state.get("sources"):
        raise ValueError("Reveal reference graphs first")
    key = identity(body["id"])
    if kind == "register":
        if key in state["trials"]:
            raise ValueError("Repeated trial")
        required(body,"change","control","test","falsifier","constraints","split")
        identity(body["mechanism"])
        identity(body["family"])
        if body["metric"] not in ("rmse","mean_loss","mean_reward","wp2"):
            raise ValueError("Unsupported paired metric")
        if body["phase"] not in ("exploration","confirmation","retrospective"):
            raise ValueError("Declare the evaluation phase")
        if body.get("analogy"):
            required(body["analogy"],"origin","mapping","where_it_breaks")
        else:
            anchors = {(r["id"],n["method"]) for r in state["sources"] for n in r["nodes"]}
            if (body.get("source"),body["mechanism"]) not in anchors:
                raise ValueError("Link an actual source method or provide an analogy")
        if not isinstance(body.get("lineage",[]),list):
            raise ValueError("Expected lineage list")
        for value in body.get("lineage",[]):
            identity(value)
        state["trials"][key] = body
    elif kind == "result":
        trial = lookup(state,key)
        if body["registration"] != digest(trial):
            raise ValueError("Mismatched registration")
        state["results"][key] = body
    else:
        raise ValueError("Unknown action")


def replay(root):
    state = dict(trials={},results={},head=None,length=0)
    for i, path in enumerate(sorted(Path(root).glob("*.event.json")),1):
        obj = json.loads(path.read_bytes())
        if (path.name != f"{i:06}.event.json" or obj["previous"] != state["head"] or
                digest(obj["payload"]) != obj["checksum"]):
            raise ValueError("Broken event chain")
        apply(state,obj["payload"]["action"],obj["payload"]["value"])
        state.update(head=digest(obj),length=i)
    return state


def record(root, kind, body, *, previous=None):
    root = Path(root)
    root.mkdir(exist_ok=True,parents=True)
    state = replay(root)
    if previous is not None and previous != state["head"]:
        raise ValueError("The study has changed")
    apply(state,kind,body)
    payload = dict(action=kind,value=body)
    obj = dict(previous=state["head"],time=datetime.now(timezone.utc).isoformat(),
               payload=payload,checksum=digest(payload))
    # No replacement on concurrent writers. A receipt can be anchored in a separate repository.
    with tempfile.NamedTemporaryFile(dir=root,delete=False) as t:
        temp = Path(t.name)
        t.write((json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())
    try:
        os.link(temp,root/f"{state['length']+1:06}.event.json")
    finally:
        temp.unlink(missing_ok=True)
    return digest(obj)


def paired(path, metric, draws=2000):
    """One unit per row. WP rows are per-sequence sufficient statistics, never correlations."""
    with np.load(path,allow_pickle=False) as obj:
        units, folds, a, b = [obj[k] for k in ("unit","fold","control","candidate")]
    n = len(units)
    if (units.ndim != 1 or n < 2 or len(set(units.tolist())) != n or folds.shape != (n,) or
            units.dtype.kind not in "iuUS" or folds.dtype.kind not in "iu" or
            a.shape != b.shape or len(a) != n or not (np.isfinite(a).all() and np.isfinite(b).all())):
        raise ValueError("Unpaired, duplicate, malformed or nonfinite units")
    a,b = a.astype(float), b.astype(float)
    if metric == "wp2":
        from benchmarks.system.connectome_grade import correlation
        if (a.shape != (n,6,2) or not np.array_equal(a[:,[0,1,3]],b[:,[0,1,3]]) or
                (a[:,0]<0).any() or (a[:,0].sum(axis=0)<=0).any()):
            raise ValueError("Need shared WP target moments")
        def score(t):
            return correlation(t.reshape(-1,6,2)).mean(axis=1)
    else:
        if a.shape != (n,) or metric not in ("mean_loss","mean_reward","rmse"):
            raise ValueError("Supply one scalar per evaluation unit")
        if metric == "rmse":
            a, b = a*a,b*b
        def score(t):
            avg = t[:,0]/n
            return np.sqrt(avg) if metric == "rmse" else avg
    a, b = a.reshape(n,-1), b.reshape(n,-1)
    direction = 1 if metric in ("wp2","mean_reward") else -1
    original = float(score(a.sum(0,keepdims=True))[0])
    candidate = float(score(b.sum(0,keepdims=True))[0])
    rng = np.random.default_rng(4113)
    deltas = []
    batch = max(1,min(250,500000//n))
    for k in range(0,draws,batch):
        weights = np.zeros((min(draws-k,batch),n))
        for f in np.unique(folds):
            take = folds==f
            size = int(take.sum())
            if size < 2:
                raise ValueError("Resample at least two independent units per stratum")
            weights[:,take] = rng.multinomial(size,[1/size]*size,size=len(weights))
        deltas.extend(direction*(score(weights@b)-score(weights@a)))
    lo, hi = np.quantile(deltas,[.025,.975])
    return dict(control=original,candidate=candidate,units=n,draws=draws,
                gain=direction*(candidate-original), interval=[float(lo),float(hi)],
                status="positive" if lo > 0 else "negative" if hi < 0 else "uncertain")


def measure(root, trial, path):
    state = replay(root)
    registration = lookup(state,trial)
    before = sha(path)
    outcome = paired(path,registration["metric"])
    if sha(path) != before:
        raise ValueError("Changed evaluation input")
    return record(root,"result",dict(id=trial,registration=digest(registration),artifact=before,**outcome),
                  previous=state["head"])


def lessons(state, target, exclude=()):
    """No outcome, example or hint from the target family. A card cannot edit a policy."""
    if not state.get("sources"):
        raise ValueError("Missing sealed analysis and source comparison")
    target = identity(target)
    blocked = set(exclusion_keys([target,*exclude]))
    origin = state["own"]["family"]
    inherited = [origin,*state["own"].get("lineage",[])]
    inherited += [n["evidence"] for r in state["sources"] for n in r["nodes"]]
    inherited += [r["rank_evidence"] for r in state["sources"] if r.get("rank_evidence")]
    # Do not let filtering remove a negative result and turn the remainder into an endorsement.
    if blocked.intersection(exclusion_keys(inherited)):
        return []
    cards = {}
    seen = set()
    for trial in state["trials"].values():
        key = trial["mechanism"]
        family = trial["family"]
        sources = set(exclusion_keys([family,*trial.get("lineage",[])]))
        card = cards.setdefault(key,dict(method=key,origin=origin,studies=[],confirmations=[],excluded=False))
        if blocked & sources:
            card["excluded"] = True
            continue
        result = state["results"].get(trial["id"])
        if trial.get("analogy"):
            provenance = {"kind":"analogy","origin":trial["analogy"]["origin"]}
        else:
            anchor = next(n for r in state["sources"] if r["id"] == trial["source"]
                          for n in r["nodes"] if n["method"] == key)
            provenance = {"kind":anchor["evidence_kind"],"anchor":anchor["evidence"]}
        evidence = dict(trial=trial, result=result,provenance=provenance)
        card["studies"].append(evidence)
        if (result and result["status"] == "positive" and trial["phase"] == "confirmation"
                and not (sources & set(exclusion_keys([origin]))) and result["artifact"] not in seen):
            contrast = digest({k:trial[k] for k in ("change","control","metric","constraints")})
            card["confirmations"].append((contrast,sources))
            seen.add(result["artifact"])
    answer = []
    for card in cards.values():
        if card.pop("excluded"):
            continue
        supports = card.pop("confirmations")
        independent = any(c1 == c2 and a.isdisjoint(b) for i,(c1,a) in enumerate(supports)
                          for c2,b in supports[:i])
        outcomes = {r["result"]["status"] if r["result"] else "pending" for r in card["studies"]}
        if "negative" in outcomes:
            card["state"] = "conflicting" if "positive" in outcomes else "counterexample"
        elif independent and outcomes == {"positive"}:
            card["state"] = "replicated-in-supplied-panels"
        else:
            card["state"] = "hypothesis"
        answer.append(card)
    return answer


def archived(slug):
    """Import task-specific comparison records only AFTER the local answer is sealed."""
    root = Path(__file__).resolve().parents[1]/"benchmarks"/"campaign"
    output = []
    for path in sorted(root.glob("*graph*.json")):
        for graph in json.loads(path.read_bytes()):
            if graph.get("role") == "ranked_reference" and graph["slug"] == slug:
                verify_graph(graph)
                output.append(dict(graph, family=slug, id="entry-"+str(graph["rank"])))
    if not output:
        raise ValueError("No matching ranked mechanism graphs. Supply explicit references.")
    return sorted(output,key=lambda r:r["rank"])


def diagram(state):
    """Mermaid with identifier-only labels. Source text cannot inject links or directives."""
    if not state.get("sources"):
        raise ValueError("Reveal graphs first")
    lines = ["flowchart TB"]
    changed = {r["source"]: r for r in state["comparison"]}
    for index,graph in enumerate([state["own"],*state["sources"]]):
        ref = graph["id"] if index else "original"
        lines.append(f'  subgraph g{index}["{ref}"]')
        ids = {n["id"]: f"n{index}_{j}" for j,n in enumerate(graph["nodes"])}
        for node in graph["nodes"]:
            key = node["stage"] + "/" + node["method"]
            tag = ""
            if index:
                if node["evidence_kind"] == "secondary":
                    tag = "secondary report"
                elif key in changed[ref]["rewired"]:
                    tag = "different inputs"
                elif key in changed[ref]["absent_from_record"]:
                    tag = "not in original"
            elif node.get("status") == "tested-separately":
                tag = "tested separately"
            label = key if not tag else f"{key} ({tag})"
            lines.append(f'    {ids[node["id"]]}["{label}"]')
            for parent in node["requires"]:
                lines.append(f'    {ids[parent]} --> {ids[node["id"]]}')
        lines.append("  end")
    return "\n".join(lines)


def verify_results(state, folder):
    for trial, receipt in state["results"].items():
        file = Path(folder)/(identity(trial)+".npz")
        if not file.is_file() or sha(file) != receipt["artifact"]:
            raise ValueError("Changed evaluation panel")
        obs = paired(file,state["trials"][trial]["metric"])
        for k,v in obs.items():
            if isinstance(v,str):
                if receipt[k] != v:
                    raise ValueError("Changed verdict")
            elif not np.allclose(v,receipt[k],rtol=1e-10,atol=1e-12):
                raise ValueError("Changed result")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action",required=True)
    for name in ("seal","reveal","archive","register","measure","verify","diagram","lessons"):
        sub = commands.add_parser(name)
        sub.add_argument("root",type=Path)
        if name in ("seal","reveal","register"):
            sub.add_argument("spec",type=Path)
        if name == "seal":
            sub.add_argument("--artifact",type=Path,required=True)
        if name == "measure":
            sub.add_argument("trial")
            sub.add_argument("file",type=Path)
        if name == "verify":
            sub.add_argument("--results",type=Path)
            sub.add_argument("--head")
            sub.add_argument("--artifact",type=Path)
        if name == "lessons":
            sub.add_argument("--target",required=True)
            sub.add_argument("--exclude",action="append",default=[])
    args = cli.parse_args()
    if args.action == "archive":
        prior = replay(args.root)
        if not prior.get("own") or prior.get("sources"):
            raise ValueError("Seal exactly one original before reading the archive")
        answer = record(args.root,"reveal",archived(prior["own"]["family"]),previous=prior["head"])
    elif args.action == "measure":
        answer = measure(args.root,args.trial,args.file)
    elif args.action == "diagram":
        print(diagram(replay(args.root)))
        return
    elif args.action in ("verify","lessons"):
        state = replay(args.root)
        if not state["length"]:
            raise ValueError("Empty study")
        if args.action == "verify":
            if args.head and args.head != state["head"]:
                raise ValueError("Unexpected ledger head")
            if args.artifact and sha(args.artifact) != state["own"]["artifact"]:
                raise ValueError("Changed original solution")
            if args.results:
                verify_results(state,args.results)
            answer = state
        else:
            answer = lessons(state,args.target,args.exclude)
    else:
        body = json.loads(args.spec.read_bytes())
        if args.action == "seal":
            body["artifact"] = sha(args.artifact)
        answer = record(args.root,args.action,body)
    print(json.dumps(answer,indent=2,ensure_ascii=False,allow_nan=False))


if __name__ == "__main__":
    main()
