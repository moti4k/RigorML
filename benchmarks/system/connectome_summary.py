"""Produce a score-only report. Raw inputs, manifests, per-unit records and fitted weights stay local."""
import argparse
import json
from pathlib import Path

from .connectome_grade import read


def summary(folder):
    main = read(folder/"graded.json")
    adaptation = read(folder/"adapt"/"results.json")
    held = read(folder/"confirmation"/"results.json")
    if len(main["receipts"]) != 28 or main.get("official_max_error",1.)>1e-9:
        raise ValueError("Missing complete training or official WP comparison")
    deployment = read(folder/"research"/"checks.json")
    final = read(folder/"joint"/"checks.json")
    return dict(joint_export={k:final[k] for k in ("arm","fold","seeds","bytes","steps","distinct_sequences",
                       "deterministic_reset","max_error","certified")},
                purpose="Retrospective development on previously explored task. No public submissions.",
                protocol={k:main["protocol"][k] for k in ("code","seeds","folds","test","epochs","block","batch","torch")},
                wp_disagreement=main["official_max_error"], panels=main["panels"],slices=main["slices"],
                primary=main["primary"],versus_raw=main["versus_raw"],adaptation=adaptation,
                confirmation=held, export={k:deployment[k] for k in ("arm","fold","seeds","bytes","steps",
                                            "distinct_sequences","deterministic_reset","max_error","certified")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    result = summary(args.folder)
    with args.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
