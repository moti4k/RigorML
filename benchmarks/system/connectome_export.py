"""Build a reproducible research archive and test a full CPU sequence against native FP32."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
import pyarrow.parquet as pq
import torch

from . import connectome_panel as core


def choose(report, adapted):
    scores = report["panels"]["scored_valid"]["models"]
    choices = {"raw":scores["raw"]["wp"]}
    def beats(table, arm, base):
        return all(table[arm+suffix]["wp"]>table[base+suffix]["wp"] for suffix in ("","/113","/419"))
    for name in core.TESTED[1:]:
        if (report["versus_raw"][name]["interval"][0]>0 and beats(scores,name,"raw")
                and all(beats(report["slices"][f"fold{i}"],name,"raw") for i in core.FOLDS)):
            choices[name] = scores[name]["wp"]
    for name in ("truth","past","future"):
        if (adapted["versus_base"][name]["interval"][0]>0 and beats(adapted["scored"],name,"base")
                and all(beats(t,name,"base") for t in adapted["folds"].values())):
            choices["adapt_"+name] = adapted["scored"][name]["wp"]
    return max(choices,key=choices.get),choices


def supported(held):
    scores = [held["scored"], *held["folds"].values()]
    return held["contrasts"]["joint"]["interval"][0]>0 and all(
        table["joint"+suffix]["wp"]>table["future_student"+suffix]["wp"]
        for table in scores for suffix in ("","/113","/419"))


def build(root, datasets, output, confirmed=False):
    from utils import DataPoint, FEATURE_COLUMNS
    torch.set_num_threads(1)
    output.mkdir(exist_ok=True,parents=True)
    grade = json.loads((root/"graded.json").read_bytes())
    adapt = json.loads((root/"adapt"/"results.json").read_bytes())
    selected,eligible = choose(grade,adapt)
    if confirmed:
        held = json.loads((root/"confirmation/results.json").read_bytes())
        if not supported(held):
            raise ValueError("Insufficient repeat evidence for a joint export")
        selected = "joint"
        eligible = {name:held["scored"][name]["wp"] for name in ("future_student","joint")}
        sub = root/"confirmation/f0"
    else:
        sub = root/("adapt" if selected.startswith("adapt_") else "panel")/"f0"
    name = selected.removeprefix("adapt_")
    if FEATURE_COLUMNS != core.COLUMNS or name.endswith("teacher"):
        raise ValueError("Wrong deployment type")
    models,hashes = [], []
    for seed in core.SEEDS:
        weights = sub/f"{seed}_{name}.pt"
        receipt = json.loads(weights.with_suffix(".json").read_bytes())
        if core.checksum(weights) != receipt["weights"]:
            raise ValueError("Changed weights")
        hashes.append(receipt["weights"])
        net = core.Model(112).eval()
        net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
        models.append(net)
    params = {k:np.stack([net.state_dict()[k].numpy() for net in models]) for k in models[0].state_dict()}
    archive = output/"connectome_research.zip"
    code = Path(__file__).with_name("connectome_callback.py")
    with tempfile.TemporaryDirectory() as work:
        stage = Path(work)
        np.savez(stage/"weights.npz",contrast=selected=="contrast",**params)
        with ZipFile(archive,"x") as z:
            for file,source in (("solution.py",code),("weights.npz",stage/"weights.npz")):
                z.writestr(ZipInfo(file),source.read_bytes(),compress_type=ZIP_DEFLATED)
        with ZipFile(archive) as z:
            z.extractall(stage)
        spec = importlib.util.spec_from_file_location("solution",stage/"solution.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        callback = module.PredictionModel()
        split = json.loads((root/"panel/f0/split.json").read_bytes())
        if confirmed:
            split = {"valid":json.loads((sub/"split.json").read_bytes())}
        pqfile = pq.ParquetFile(datasets/"valid.parquet")
        checks,first = [],None
        for row in [*split["valid"][:2],split["valid"][0]]:
            data = pqfile.read_row_group(row["row_group"])
            x = np.stack([data[c].to_numpy() for c in core.COLUMNS],axis=1).astype("f")
            with torch.no_grad():
                frames = core.represent(torch.from_numpy(x)[None],name)
                expected = torch.stack([model(frames)[0][0] for model in models]).mean(0).numpy()
            pred = [callback.predict(DataPoint(row["seq_ix"],t,t>=core.WARM,v)) for t,v in enumerate(x)]
            if any(p is not None for p in pred[:core.WARM]) or len(pred)!=20000:
                raise ValueError("Warm-up contract failure")
            arr = np.stack(pred[core.WARM:])
            err = float(np.max(np.abs(arr-expected[core.WARM:])))
            if not np.isfinite(err) or err>2e-5:
                raise ValueError(f"Native and callback outputs differ by {err}")
            if first is None:
                first = arr
            checks.append(err)
        if not np.array_equal(arr,first):
            raise ValueError("Nondeterministic reset")
    report = dict(arm=selected,fold=0,seeds=list(core.SEEDS),hashes=hashes,sha256=core.checksum(archive),
                  bytes=archive.stat().st_size,steps=60000,distinct_sequences=2,deterministic_reset=True,
                  max_error=max(checks),eligible_pooled_outside_fit=eligible,certified=False,
                  scope="Research only. Two distinct sequences. No full replay or public evaluation.")
    core.freeze(output/"checks.json",report)
    print(report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root","datasets","output"):
        cli.add_argument(k,type=Path)
    cli.add_argument("--confirmed",action="store_true",help="Require evidence for the joint model on the second panel")
    args = cli.parse_args()
    build(args.root,args.datasets,args.output,args.confirmed)
