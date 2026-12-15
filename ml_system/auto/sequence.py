"""Replay a project ledger. The scheduler suggests experiments and never runs a plan as code."""

from graphlib import TopologicalSorter
import re


def key(s):
    if not isinstance(s, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", s):
        raise ValueError("Use lowercase IDs with digits, dot, underscore or dash")
    return s


def title(s):
    if not isinstance(s, str) or not s.strip() or not s.isprintable():
        raise ValueError("Use nonempty single-line text")
    return s


def positive(n):
    if type(n) is not int or n <= 0:
        raise ValueError("Expected a positive whole number of minutes")
    return n


def add(rows, tasks):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Supply a list of acceptance checks")
    for r in rows:
        if set(r) != {"id", "area", "check"} or key(r["id"]) in tasks:
            raise ValueError("Provide unique checks with id, area and check")
        title(r["area"])
        title(r["check"])
        tasks[r["id"]] = dict(
            **r,
            status="open",
            note="",
            evidence=[],
            needs=[],
            action="",
            last=0,
            minutes=0,
            attempts=0,
            stalls=0,
            passed_at=None,
            basis={},
        )


class Plan:
    def __init__(self, spec):
        self.tasks = {}
        add(spec, self.tasks)
        self.revision = 1
        self.minutes = 0
        self.limit = None
        self.context = None
        self.focus = None
        self.previous = None
        self.streak = 0
        self.history = []
        self.moves = set()

    def revise(self, patch):
        if not patch or set(patch) - {"add", "requires", "actions", "budget_minutes", "context"}:
            raise ValueError("Use add, requires, actions or budget_minutes")
        if "context" in patch:
            ctx = patch["context"]
            if self.context is not None or any(r["last"] for r in self.tasks.values()):
                raise ValueError("Keep the original objective and research boundary")
            if set(ctx) != {"topic", "data", "domain", "mode"}:
                raise ValueError("Provide the original brief")
            self.context = {k: title(v) for k, v in ctx.items()}
        if "add" in patch:
            add(patch["add"], self.tasks)
        if "budget_minutes" in patch:
            self.limit = positive(patch["budget_minutes"])
        if not all(isinstance(patch.get(field, {}), dict) for field in ("actions", "requires")):
            raise ValueError("Supply mappings by ID")
        for task, needs in patch.get("requires", {}).items():
            if (
                task not in self.tasks
                or not isinstance(needs, list)
                or len(needs) != len(set(needs))
                or set(needs) - self.tasks.keys()
            ):
                raise ValueError("Check prerequisites and IDs")
            self.tasks[task]["needs"] = sorted(needs)
        # Fail before appending an event, including indirect cycles.
        tuple(self.order())
        for task, action in patch.get("actions", {}).items():
            row = self.tasks[task]
            if title(action).casefold().strip() != row["action"].casefold().strip():
                row.update(action=action, stalls=0)
        self.revision += 1
        self.focus = None

    def order(self):
        return TopologicalSorter({k: r["needs"] for k, r in self.tasks.items()}).static_order()

    def apply(self, e, n):
        note = title(e["note"])
        if "patch" in e:
            self.revise(e["patch"])
            self.history.append(dict(event=n, revision=self.revision, reason=note, changes=e["patch"]))
            return
        k, state = e["id"], e["status"]
        if k not in self.tasks or state not in ("open", "active", "passed", "blocked"):
            raise ValueError("Unknown ID or status")
        row = self.tasks[k]
        attempt = e.get("trial")
        # Administrative edits are not a second source of evidence for deeper search.
        ids = {(k, ev["sha256"]) for ev in e["evidence"]}
        fresh = bool(ids - self.moves)
        self.moves.update(ids)
        if state == "passed" and not e["evidence"]:
            raise ValueError("Passing requires a real evidence file")
        self.focus = None
        if attempt:
            result = attempt["outcome"]
            if result not in ("progress", "flat", "refuted", "passed", "blocked"):
                raise ValueError("Unknown trial outcome")
            if state != (result if result in ("blocked", "passed") else "active"):
                raise ValueError("Trial outcome disagrees with status")
            if state == "active":
                row["action"] = title(attempt["next_test"])
            minutes = positive(attempt["minutes"])
            version = title(attempt["version"])
            if result == "progress" and not e["evidence"]:
                raise ValueError("To request more depth include supporting evidence")
            # Relabeling the same bytes, file or version is not additional evidence.
            self.streak = self.streak + 1 if k == self.previous else 1
            self.previous = k
            progress = fresh and result == "progress"
            row["stalls"] = 0 if progress or state == "passed" else row["stalls"] + 1
            if progress and self.streak == 1:
                self.focus = k
            row["attempts"] += 1
            row["minutes"] += minutes
            self.minutes += minutes
            row.update(version=version, outcome=result, fresh=fresh)
            self.history.append(
                dict(event=n, revision=self.revision, id=k, note=note, fresh=fresh, **attempt)
            )
        elif state == "active" and row["status"] == "active" and not fresh:
            row["stalls"] += 1
        row.update(status=state, note=note, evidence=e["evidence"], last=n)
        if state == "passed":
            row.update(stalls=0, passed_at=n, basis={p: self.tasks[p]["passed_at"] for p in row["needs"]})

    def report(self, good):
        counts, areas, waiting, reframe, choices = {}, {}, {}, [], []
        for k in self.order():
            row = self.tasks[k]
            needs = row["needs"]
            missing = [p for p in needs if self.tasks[p]["status"] != "passed"]
            if missing:
                waiting[k] = missing
            if row["status"] == "passed" and (
                missing or row["basis"] != {p: self.tasks[p]["passed_at"] for p in needs}
            ):
                row["status"] = "stale"
            if row["status"] != "blocked" and not all(map(good, row["evidence"])):
                row["status"] = "stale"
            state = row["status"]
            counts[state] = counts.get(state, 0) + 1
            area = row["area"]
            areas[area] = max(areas.get(area, 0), row["last"])
            if state in ("passed", "blocked") or missing:
                continue
            if row["stalls"] >= 2:
                reframe.append(k)
                continue
            choices.append(k)
        # Visit every ready area. Within an area rotate through its checks too.
        index = {k: i for i, k in enumerate(self.tasks)}

        def priority(k):
            row = self.tasks[k]
            return (k != self.focus, areas[row["area"]], row["last"], index[k])

        if self.focus is not None and self.tasks[self.focus]["status"] == "stale":
            self.focus = None
        choices.sort(key=priority)
        first = {}
        for k in choices:
            first.setdefault(self.tasks[k]["area"], k)
        choices = list(first.values()) + [k for k in choices if first[self.tasks[k]["area"]] != k]
        done = counts.get("passed", 0) == len(self.tasks)
        remaining = self.limit - self.minutes if self.limit is not None else None
        if done:
            why = "complete"
        elif remaining is not None and remaining <= 0:
            choices = []
            why = "budget"
        elif not choices:
            why = "reframe" if reframe else "blocked"
        elif choices[0] == self.focus:
            why = "deepen"
        elif self.tasks[choices[0]]["status"] == "stale":
            why = "recheck"
        else:
            why = "rotate"
        handoff = None
        if choices:
            r = self.tasks[choices[0]]
            handoff = {k: r[k] for k in ("id", "area", "check", "note", "attempts", "minutes", "needs")}
            handoff.update(test=r["action"] or r["check"], version=r.get("version"))
        return dict(
            revision=self.revision,
            context=self.context,
            counts=counts,
            next=choices[:5],
            reason=why,
            handoff=handoff,
            waiting=waiting,
            reframe=reframe,
            minutes=self.minutes,
            remaining_minutes=remaining,
            complete=done,
            checks=list(self.tasks.values()),
            history=self.history,
        )
