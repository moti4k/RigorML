"""Keep a host agent's first fitted model while testing independently proposed alternatives."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

from . import challenge_policy as policy
from . import structure, workflow
from .fit_budget import sha
from .sealed import read, task_from, write
from .task import feature_frame, score

CONTROL = "control"
ORIGINS = ("independent", "data", "paper", "competition", "prior")


def seal(path, obj):
    """Create one complete receipt or leave the name available after an interruption."""
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "receipt"
        write(staged, obj)
        os.link(staged, path)


@contextmanager
def lock(root):
    import fcntl
    with (root / ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def verify(path, expected):
    if not path.is_file() or sha(path) != expected:
        raise ValueError(f"Changed or missing artifact {path.name}")
    return path


def isolation(mode):
    if mode == "strict":
        mode = "macos" if sys.platform == "darwin" else "linux"
    return workflow.isolation_mode(mode)


def start(root, csv, cfg, script, idea, *, mode="strict", hide=(), control_recipe=None, lab=None):
    root, csv = Path(root).resolve(), Path(csv).resolve()
    script = Path(script).resolve() if script else None
    if not idea.strip() or bool(script) == bool(control_recipe) or (script and not script.is_file()):
        raise ValueError("Supply the original solution and rationale")
    mode = isolation(mode)
    hidden = [str(Path(p).resolve(strict=True)) for p in hide]
    if not all(Path(p).is_file() for p in hidden) or (hidden and mode == "phases"):
        raise ValueError("Only isolated workers can mask extra files")
    source_hash = sha(csv)
    frame = pd.read_csv(csv)
    cfg = policy.contract(cfg, frame)
    task = task_from(cfg)
    parts, folds = policy.partition(frame, cfg)
    labels = np.unique(task.target_values(frame.iloc[parts["dev"]])).tolist() if task.classification else None
    if sha(csv) != source_hash:
        raise ValueError("Input changed during preparation")
    root.mkdir(parents=True, mode=0o700)
    with lock(root):
        (root / "held").mkdir(mode=0o700)
        (root / "arms").mkdir()
        files = {}
        for role, indices in parts.items():
            path = root / ("dev.parquet" if role == "dev" else f"held/{role}.parquet")
            frame.iloc[indices].to_parquet(path, index=False)
            files[role] = sha(path)
        # Keep the mapping back to original rows separate from development inputs.
        write(root / "held/rows.json", {k: v.tolist() for k, v in parts.items()})
        write(root / "folds.json", folds)
        seal(root / "run.json", dict(lab=lab, config=cfg, source=str(csv), source_sha256=source_hash, isolation=mode,
                                      hidden=hidden, files=files, labels=labels, folds=sha(root / "folds.json"),
                                      excluded_rows=len(frame)-sum(map(len, parts.values())),
                                      rows={k: len(v) for k, v in parts.items()}))
        run = Run(root)
        return run.fit(CONTROL, "original", idea, script=script, recipe=control_recipe)


class Run:
    """One local run. Mutating operations must hold lock(root)."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.run = read(self.root / "run.json")
        self.cfg = self.run["config"]
        self.task = task_from(self.cfg)
        self.labels = np.array(self.run["labels"]) if self.task.classification else None
        self.id = sha(self.root / "run.json")
        self.arms = self.root / "arms"
        self.shortlist = self.root / "shortlist.json"
        self.decision = self.root / "decision.json"
        self.report = self.root / "audit.json"

    def data(self, role):
        path = self.root / ("dev.parquet" if role == "dev" else f"held/{role}.parquet")
        return pd.read_parquet(verify(path, self.run["files"][role]))

    def entries(self):
        return sorted(p.parent.name for p in self.arms.glob("*/attempt.json"))

    def attempt(self, name):
        arm = self.arms / name
        info = read(arm / "attempt.json")
        if info["run"] != self.id or info["name"] != name:
            raise ValueError("Changed contract or arm")
        if info["script"]:
            verify(arm / "entry.py", info["script"])
        return info

    def result(self, name):
        folder = self.arms / name
        info = self.attempt(name)
        row = read(folder / "result.json")
        verify(folder / "attempt.json", row["attempt"])
        if row["status"] == "ok":
            verify(folder / "model.joblib", row["model"])
            verify(folder / "oof.npy", row["oof"])
        elif name == CONTROL:
            raise ValueError("No usable control")
        return {**info, **row}

    def receipts(self):
        return {k: sha(self.arms / k / "result.json") for k in self.entries()}

    def invoke(self, work):
        mode = self.run["isolation"]
        csv = Path(self.run["source"])
        blocked = [Path(p) for p in self.run["hidden"]]
        prefix = []
        probe = []
        if mode != "phases":
            if not all(p.is_file() for p in [csv, *blocked]):
                raise ValueError("Cannot verify all input masks")
            probe = [csv, self.root / "run.json", *blocked]
            if isolation(mode) == "macos":
                prefix = workflow.sandbox_command([csv, self.root, *blocked])
                probe = ["-c", workflow.ISOLATION_PROBE, *probe]
            else:
                mask = work / ".mask"
                mask.touch(mode=0)
                prefix = workflow.linux_command(csv, self.root, work, mask, blocked)
                probe = ["-c", workflow.LINUX_PROBE, os.readlink("/proc/self/ns/net"), *probe]
        env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT", "DYLD_LIBRARY_PATH",
                                         "LD_LIBRARY_PATH") if k in os.environ}
        env.update({"HOME": str(work), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})
        for args in filter(bool, (probe, ["-m", "ml_system.challenge_worker", work])):
            try:
                subprocess.run([*prefix, sys.executable, *args], check=True, env=env,
                               capture_output=True, timeout=self.cfg["timeout"])
            except subprocess.CalledProcessError as exc:
                detail = exc.stderr.decode(errors="replace").strip().splitlines()
                raise RuntimeError(detail[-1][:400] if detail else f"Worker failed ({exc.returncode})") from exc

    def worker(self, name, data, folds=None):
        arm = self.arms / name
        info = self.attempt(name)
        with tempfile.TemporaryDirectory(dir=self.root.parent) as temp:
            work = Path(temp)
            if info["script"]:
                shutil.copyfile(arm / "entry.py", work / "entry.py")
                verify(work / "entry.py", info["script"])
            if folds is None:
                saved = self.result(name)
                shutil.copyfile(arm / "model.joblib", work / "model.joblib")
                verify(work / "model.joblib", saved["model"])
                data = feature_frame(data, self.task)
            else:
                # The worker does not need release metadata, the absolute clock, or excluded inputs.
                data = data.loc[:, [*self.cfg["task"]["features"], self.task.target]]
            write(work / "job.json", dict(task=self.cfg["task"], labels=self.run["labels"], splits=folds,
                                          action="predict" if folds is None else "fit",
                                          seed=self.cfg["seed"], recipe=info["recipe"]))
            data.to_parquet(work / "input.parquet", index=False)
            self.invoke(work)
            preds = np.load(work / "pred.npy", allow_pickle=False)
            if folds is None:
                return policy.check(preds, len(data), self.labels)
            scores = policy.dev_scores(self.task, data, folds, self.labels, preds)
            shutil.copyfile(work / "model.joblib", arm / "model.joblib")
            np.save(arm / "oof.npy", preds, allow_pickle=False)
            return dict(scores=scores, model=sha(arm / "model.joblib"), oof=sha(arm / "oof.npy"))

    def fit(self, name, origin, idea, *, script=None, recipe=None, source=None):
        if self.shortlist.exists() or self.decision.exists():
            raise ValueError("Selection is closed")
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,62}", name) or not idea.strip():
            raise ValueError("Use a lowercase arm name and a testable idea")
        if bool(script) == bool(recipe):
            raise ValueError("Provide exactly one script or recipe")
        entries = self.entries()
        if name == CONTROL:
            if entries or origin != "original":
                raise ValueError("Use start to freeze the original script")
        else:
            self.result(CONTROL)
            if origin not in ORIGINS or (origin in ("paper", "competition", "prior") and not (source or "").strip()):
                raise ValueError("Declare the origin and cite external evidence")
        if name in entries:
            raise ValueError("Arm already attempted")
        cost = self.cfg["folds"] + 1
        if (len(entries) + 1) * cost > self.cfg["max_fits"]:
            raise ValueError("Fit budget exhausted")
        arm = self.arms / name
        arm.mkdir()
        if script:
            shutil.copyfile(script, arm / "entry.py")
        seal(arm / "attempt.json", dict(name=name, run=self.id, origin=origin, idea=idea, source=source,
                                        recipe=recipe, script=sha(arm / "entry.py") if script else None,
                                        fit_charge=cost))
        before = time.monotonic()
        result = dict(attempt=sha(arm / "attempt.json"))
        try:
            folds = read(verify(self.root / "folds.json", self.run["folds"]))
            result.update(status="ok", **self.worker(name, self.data("dev"), folds))
        except Exception as exc:
            result.update(status="failed", error=type(exc).__name__, detail=str(exc)[:500])
            raise
        finally:
            result["seconds"] = round(time.monotonic() - before, 3)
            if "status" in result:
                seal(arm / "result.json", result)
        return self.result(name)

    def context(self):
        return dict(metric=self.task.metric, split=self.task.split, modality="text" if self.task.text else "table")

    def research(self, prior=None, brief=None):
        """Retrieve ideas only after the control exists. Never propose settings from audit scores."""
        from . import investigate
        original = self.result(CONTROL)
        if self.shortlist.exists():
            raise ValueError("Selection is closed")
        if (brief or prior) and len(self.entries()) != 1:
            raise ValueError("Refine the brief before challengers are registered")
        path = self.root / ("refined.json" if brief else "research.json")
        if path.exists():
            if prior or (brief and read(path)["report"]["task"] != brief):
                raise ValueError("Research scope already frozen")
            cached = read(path)
            if cached["control"] != original["model"] or cached["run"] != self.id:
                raise ValueError("Research belongs to another run")
            return cached["summary"]
        previous = None
        if prior:
            if self.cfg["exclude"]:
                raise ValueError("Prior-run memory is disabled for excluded contests")
            old = Run(prior)
            lesson = read(old.root / "lesson.json")
            verify(old.report, lesson["audit"])
            if old.context() != self.context() or old.run["source_sha256"] == self.run["source_sha256"]:
                raise ValueError("Use a different dataset with matching modality, split and metric")
            previous = {k: lesson[k] for k in ("hypotheses", "decision", "selected")}
        dev = self.data("dev")
        task = self.task
        columns = list(dict.fromkeys([*self.cfg["task"]["features"], task.target,
                                     *filter(None, [task.group, task.time])]))
        report = investigate.plan(brief or self.cfg["brief"] or task.name, dev[columns], task.target,
                                  task="classification" if task.classification else "regression",
                                  metric=task.metric, group=task.group, time=task.time,
                                  exclude=self.cfg["exclude"])
        geometry = structure.analyze(dev[columns], task.target, time=task.time, group=task.group,
                                     classification=task.classification, seed=self.cfg["seed"])
        geometry["original_errors"] = structure.error_slices(
            dev, task, read(verify(self.root / "folds.json", self.run["folds"])),
            np.load(self.arms / CONTROL / "oof.npy", allow_pickle=False), self.labels)
        from .campaign import study
        capabilities = ["development", "folds", "target"]
        if task.classification:
            capabilities.append("class_labels")
        if task.time:
            capabilities.append("ordered")
        if task.text:
            capabilities.append("text")
        if geometry["numeric_total"]:
            capabilities.append("numeric")
        dossier = study.build(report["task"], exclude=self.cfg["exclude"], have=capabilities,
                              time=task.time, metric=task.metric, geometry=geometry)
        path.with_suffix(".study.html").write_text(study.render(dossier), encoding="utf-8")
        research = report["research"]
        summary = {k: len(research[k]) for k in ("papers", "team_reports", "solution_paths", "task_ideas")}
        summary.update(routes=dossier["routes"], status=report["status"], tests=[h["id"] for h in report["hypotheses"]],
                       has_prior=bool(previous))
        path.with_suffix(".html").write_text(investigate.html(report), encoding="utf-8")
        seal(path, dict(study=dossier, control=original["model"], run=self.id, summary=summary, report=report, prior=previous))
        return summary

    def nominate(self):
        if self.run.get("lab"):
            raise ValueError("This run belongs to Lab. Use lab resume.")
        if self.shortlist.exists():
            frozen = read(self.shortlist)
            if frozen["run"] != self.id or frozen["receipts"] != self.receipts():
                raise ValueError("Selection inputs changed")
            return frozen
        # A killed worker already spent its budget. It cannot be silently retried.
        for name in self.entries():
            path = self.arms / name
            if name != CONTROL and not (path / "result.json").exists():
                seal(path / "result.json", dict(status="interrupted", attempt=sha(path / "attempt.json")))
        original = self.result(CONTROL)
        dev = self.data("dev")
        folds = read(verify(self.root / "folds.json", self.run["folds"]))
        scores = {}
        for name in self.entries():
            row = self.result(name)
            if row["status"] == "ok":
                pred = np.load(self.arms / name / "oof.npy", allow_pickle=False)
                scores[name] = policy.dev_scores(self.task, dev, folds, self.labels, pred)
                if scores[name] != row["scores"]:
                    raise ValueError("Recorded development scores differ from predictions")
        scores.pop(CONTROL)
        choice = policy.screen(self.cfg, original["scores"], scores)
        frozen = dict(**choice, run=self.id, receipts=self.receipts())
        seal(self.shortlist, frozen)
        return frozen

    def choice(self):
        row = read(self.decision)
        verify(self.shortlist, row["shortlist"])
        shortlist = self.nominate()
        name = row["selected"]
        eligible = shortlist["finalist"] if row["reason"] == "confirmed" else CONTROL
        if name != eligible or row["model"] != self.result(name)["model"]:
            raise ValueError("Decision no longer matches the frozen model")
        return row

    def fallback_mask(self, frame, role):
        mask = np.zeros(len(frame), dtype=bool)
        guard = self.cfg.get("guard", [])
        if guard:
            for partition in (["dev"] if role == "confirm" else ["dev", "confirm"]):
                reference = self.data(partition)
                for c in guard:
                    known = frame[c].isin(reference[c].dropna())
                    if reference[c].isna().any():
                        known |= frame[c].isna()
                    mask |= ~known.to_numpy()
        return mask

    def compare(self, name, role):
        held = self.data(role)
        y = self.task.target_values(held)
        if self.labels is not None and not np.isin(y, self.labels).all():
            raise ValueError("Unseen class on held data")
        original = self.worker(CONTROL, held)
        alternative = original if name == CONTROL else self.worker(name, held)
        mask = self.fallback_mask(held, role) if name != CONTROL else np.zeros(len(held), bool)
        alternative[mask] = original[mask]
        if role == "confirm":
            result = policy.confirm(self.cfg, held, self.labels, original, alternative)
        else:
            a = score(self.task, y, original, self.labels)
            b = score(self.task, y, alternative, self.labels)
            result = dict(control=a, selected_score=b, gain=(b-a) * (1 if self.task.higher else -1))
        file = self.root / f"{role}.npz"
        np.savez_compressed(file, control=original, candidate=alternative)
        return dict(**result, predictions=sha(file), rows=len(held), fallback_rows=int(mask.sum()))

    def decide(self):
        if self.decision.exists():
            return self.choice()
        nominee = self.nominate()["finalist"]
        details = dict(reason="no_development_winner")
        if nominee:
            self.result(nominee)
            self.result(CONTROL)
            verify(self.root / "held/confirm.parquet", self.run["files"]["confirm"])
            try:
                details = self.compare(nominee, "confirm")
            except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                details = dict(reason="confirmation_failed", error=type(exc).__name__, detail=str(exc)[:500])
        selected = nominee if details["reason"] == "confirmed" else CONTROL
        seal(self.decision, dict(**details, selected=selected, finalist=nominee, model=self.result(selected)["model"],
                                 shortlist=sha(self.shortlist)))
        return self.choice()

    def audit(self):
        if not self.decision.exists():
            raise ValueError("Freeze the decision before auditing")
        decision = self.choice()
        if not self.report.exists():
            result = self.compare(decision["selected"], "audit")
            seal(self.report, dict(**result, decision=sha(self.decision), selected=decision["selected"],
                                   metric=self.task.metric))
        report = read(self.report)
        verify(self.decision, report["decision"])
        verify(self.root / "audit.npz", report["predictions"])
        if not (self.root / "lesson.json").exists():
            hypotheses = []
            for name in self.entries():
                record = self.result(name)
                hypotheses.append({k: record[k] for k in ("name", "origin", "source", "idea", "status")} |
                                  {"development": self.nominate()["development"].get(name)})
            seal(self.root / "lesson.json", dict(context=self.context(), hypotheses=hypotheses,
                                                decision=decision["reason"], selected=decision["selected"],
                                                audit=sha(self.report), audit_gain=report["gain"]))
        return report

    def predict(self, csv, output, baseline=False):
        name = CONTROL if baseline or not self.decision.exists() else self.choice()["selected"]
        frame = pd.read_csv(csv)
        policy.clock_values(frame, self.cfg, serving=True)
        mask = self.fallback_mask(frame, "serve") if name != CONTROL else np.zeros(len(frame), bool)
        pred = self.worker(name, frame)
        if mask.any():
            pred[mask] = self.worker(CONTROL, frame)[mask]
        if self.labels is None:
            result = pd.DataFrame({self.task.target: pred})
        else:
            result = pd.DataFrame(pred, columns=[f"probability_{v}" for v in self.labels])
            result.insert(0, "prediction", self.labels[pred.argmax(axis=1)])
        result.to_csv(output, index=False, mode="x")
        return dict(arm=name, rows=len(result), sha256=sha(output), fallback_rows=int(mask.sum()))

    def status(self):
        names = self.entries()
        states = {}
        for name in names:
            file = self.arms / name / "result.json"
            states[name] = read(file)["status"] if file.exists() else "incomplete"
        return dict(rows=self.run["rows"], excluded_rows=self.run.get("excluded_rows"), isolation=self.run["isolation"], arms=states,
                    fit_charge=len(names)*(self.cfg["folds"]+1), budget=self.cfg["max_fits"],
                    decision=self.choice() if self.decision.exists() else None,
                    audit=read(self.report) if self.report.exists() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for cmd in ("start", "research", "add", "decide", "audit", "predict", "status"):
        p = subs.add_parser(cmd)
        p.add_argument("run", type=Path)
        if cmd == "start":
            p.add_argument("--csv", type=Path, required=True)
            p.add_argument("--contract", type=Path, required=True)
            p.add_argument("--script", type=Path, required=True)
            p.add_argument("--idea", required=True)
            p.add_argument("--isolation", choices=("strict", "phases", "macos", "linux"), default="strict")
            p.add_argument("--hide", action="append", default=[], type=Path)
        elif cmd == "add":
            p.add_argument("--name", required=True)
            p.add_argument("--origin", choices=ORIGINS, required=True)
            p.add_argument("--idea", required=True)
            p.add_argument("--source")
            scripts = p.add_mutually_exclusive_group(required=True)
            scripts.add_argument("--script", type=Path)
            scripts.add_argument("--recipe")
        elif cmd == "research":
            p.add_argument("--prior", type=Path)
            p.add_argument("--brief")
        elif cmd == "predict":
            p.add_argument("--csv", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    if args.action == "start":
        response = start(args.run, args.csv, read(args.contract), args.script, args.idea,
                         mode=args.isolation, hide=args.hide)
    else:
        with lock(args.run):
            run = Run(args.run)
            if args.action == "add":
                response = run.fit(args.name, args.origin, args.idea, script=args.script,
                                   recipe=args.recipe, source=args.source)
            elif args.action == "research":
                response = run.research(args.prior, args.brief)
            elif args.action == "predict":
                response = run.predict(args.csv, args.out, args.baseline)
            else:
                response = getattr(run, args.action)()
    print(json.dumps(response, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
