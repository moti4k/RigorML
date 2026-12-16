"""Make every choice before grading any task. One task, one vote."""

import argparse
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from ml_system.auto import directions as m, seal
from ml_system.deep_eda.design import Design, Contract
from ml_system.deep_eda.encoding import score, losses
from ..transfer import inputs, config
from ..paired_tasks import contrasts

HERE = Path(__file__).parent


def sources():
    return {
        f.name: seal.sha(f)
        for f in (
            HERE / "PROTOCOL.md",
            Path(__file__),
            Path(m.__file__),
            HERE.parent / "pmlb.json",
        )
    }


def evaluate(d, rows, bank):
    return {k: float(score(d, losses(d, rows, v))) for k, v in bank.items()}


def choice(d, bank):
    n = len(d.check)

    def rank(keys):
        return min(keys, key=check.get)

    check = evaluate(d, d.check, {k: p[:n] for k, p in bank.items()})
    plain = rank(m.PLAIN)
    axes = rank((plain, *m.AXES))
    for k in m.LEARNED:
        b = "mix_" + k
        bank[b] = (bank[axes] + bank[k]) / 2
        check.update(evaluate(d, d.check, {b: bank[b][:n]}))
    learned = rank((axes, *m.LEARNED, "mix_residual", "mix_bounded"))
    return dict(check=check, plain=plain, axes=axes, learned=learned)


def run(folder, root, expected=None):
    if expected:
        frozen = seal.load(root / "decisions.json", expected)
        if frozen["sources"] != sources():
            raise ValueError("Changed sources")
    else:
        root.mkdir(mode=0o700)
    out = {}
    for name, frame in inputs(folder):
        trials = []
        for seed in [551, 552, 553]:
            d = Design(frame, Contract(**config(name, seed)["contract"]))
            key = f"{name}-{seed}"
            path = root / (key + ".npz")
            if expected:
                dec = frozen["decisions"][key]
                if seal.sha(path) != dec["sha"] or d.fingerprint != dec["data"]:
                    raise ValueError("Archive changed")
                with np.load(path, allow_pickle=False) as archive:
                    scores = evaluate(
                        d, d.audit, {k: p[len(d.check) :] for k, p in archive.items()}
                    )
                trials.append(
                    dict(
                        seed=seed,
                        score=scores,
                        **{k: dec[k] for k in ("plain", "axes", "learned", "check")},
                    )
                )
            else:
                start = time.monotonic()
                bank, _ = m.propose(
                    d.x.iloc[d.search].to_numpy(),
                    d.y[d.search],
                    d.x.iloc[np.r_[d.check, d.audit]].to_numpy(),
                    d.width,
                    seed=seed,
                )
                dec = choice(d, bank)
                np.savez(path, **bank)
                out[key] = dict(
                    **dec,
                    sha=seal.sha(path),
                    data=d.fingerprint,
                    seconds=time.monotonic() - start,
                )
        if expected:
            out[name] = trials
    if not expected:
        return seal.save(
            root / "decisions.json", dict(sources=sources(), decisions=out)
        )
    relative = {}
    for name, rows in out.items():

        def delta(k, base):
            return float(
                np.mean(
                    [
                        100
                        * (1 - r["score"][r.get(k, k)] / r["score"][r.get(base, base)])
                        for r in rows
                    ]
                )
            )

        relative[name] = dict(
            learned=delta("learned", "axes"),
            axes=0.0,
            plain=delta("plain", "axes"),
            direct=delta("residual", "linear"),
        )
    stats = contrasts(
        {
            name: {k: s[k] for k in ["learned", "axes", "plain"]}
            for name, s in relative.items()
        },
        "learned",
        maximize=True,
    )
    return dict(
        receipt=expected,
        tasks=out,
        relative_percent=relative,
        paired=stats,
        seconds=sum(v["seconds"] for v in frozen["decisions"].values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--audit")
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    if args.fetch:
        list(inputs(args.folder, True))
    with threadpool_limits(limits=1):
        ans = run(args.folder, args.root, args.audit)
    print(seal.encode(ans).decode().strip() if args.audit else ans)
