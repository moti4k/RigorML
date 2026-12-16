# Resume a long project

Keep the objective, evidence and next experiment in a private directory. The plan follows the work across chats, tool changes and restarts. It suggests where to spend attention. The researcher or an authorized worker decides what to run. No tracker command executes plan text, provisions a machine or schedules a chat.

## Start from a task

The tracker, brief and algebra checker work with Python 3.12 and no ML dependencies. Run these commands in a checkout.

```bash
mkdir -p .rigorml-runs
P=.rigorml-runs/project
H=.rigorml-runs/project.receipt
python -m rigorml auto brief "Predict failures on new production batches" \
  --mode offline --track "$P" --head-file "$H" --budget-minutes 120
python -m rigorml auto track next "$P" --head-file "$H"
```

The starter covers a contract, data, independent solution, mathematical challenge, prior evidence, trial, confirmation and delivery. A trial can start from an original solution without waiting for research. Blind mode preserves the exclusion of outside solutions. Include `--data missing` when appropriate. For a different workflow, start directly with `auto track init NEW_DIR examples/auto/checks.json --head-file NEW_FILE` or your own list of `id`, `area` and `check`. Keep the receipt outside the plan. Back up the directory and receipt separately.

## Checkpoint a decision

At the start of a trial keep the returned receipt as `START`. Confirm its budget, information boundary and proposed test. You may choose another eligible check. Use the actual version, elapsed minutes and what happened. Cite an immutable log that a reviewer can inspect.

```bash
START=$(cat "$H")
python -m rigorml auto track attempt "$P" contract progress "Reproduced the official score" \
  --version "grader-v3" --minutes 6 --next-test "Check how a duplicated group affects weighting" \
  --evidence /path/to/actual-run.json --expect "$START" --head-file "$H"
python -m rigorml auto track next "$P" --head-file "$H"
```

Use `passed` only once the acceptance condition has been met. It requires a nonempty file and verified prerequisites. `progress` asks for another test on new evidence. `flat` or `refuted` records a failed trial and a next test. `blocked` records a missing input. Use `record … open` to reopen a blocked item. Administrative `record` events keep legacy plans readable and do not count as timed trials. Minutes are self-reported. Exhaustion stops new recommendations, while the actual runtime budget belongs in the worker.

## Respond to changing evidence

```bash
python -m rigorml auto track status "$P" --head-file "$H" --full
python -m rigorml auto track revise "$P" patch.json "A new input changed the question" \
  --expect "$START" --head-file "$H"
```

Use the receipt from the moment you started the revision. The patch can add checks, set or remove prerequisites by replacing the list, revise actions and update a total authorized budget. Revisions never silently delete checks. For a different objective create a new project.

```json
{
  "add": [{"id":"clock","area":"Data","check":"Replay release timestamps"}],
  "requires": {"clock":["inputs"],"audit":["trial","clock"]},
  "actions": {"clock":"Shift receipt times by the measured transport delay"}
}
```

- **Rotate.** Prefer the ready area least recently visited, then the least recently visited check. Show alternatives across areas. A newly evidenced trial can get one consecutive follow-up. Two consecutive attempts at the same check return priority to other ready areas.
- **Reframe.** After two attempts without new supporting evidence, propose a changed test through a revision or make an explicit independent attempt. Renaming a file does not create new evidence. A different hash alone cannot establish scientific progress.
- **Recheck.** Changing a proof invalidates dependent passes. Repassing a prerequisite requires checking downstream conclusions again. A blocked or stalled project remains incomplete.
- **Recover.** Writes reject stale receipts. After an interrupted update, compare `status --full` and the numbered events with the saved receipt. Verify the extra event and its evidence before advancing an out-of-date receipt. Never reset a tracker to hide a discrepancy. Hashes detect changes relative to a retained receipt. They cannot establish that a conclusion was sound.

Open `PROGRESS.md` inside the run folder or attach the last summary with `python -m rigorml studio serve --plan "$P"`. Studio displays check titles, the next test and recent outcomes. It never needs a secret path inside a task title. Refresh the evidence check using `track next`. See [Studio](STUDIO.md).

## What the scheduler trades off

`python -m benchmarks.system.auto.sequence_trial` replays three designed cases. Eight areas share eight turns. Every check except A can finish in one turn. These are scheduling tests, with no ML quality implications.

| A behaves as follows | Active first | Pure rotation | Current recommendation |
| --- | --- | --- | --- |
| Repeated flat result | A eight times | All eight areas | All eight areas |
| Genuine progress then confirmation | A confirmed on turn 2 | A awaits turn 9 | A confirmed on turn 2 |
| Same proof reused | A eight times | All eight areas | One extra turn for A, then rotate |

An extra turn brings confirmation forward at the cost of delaying another area. If available time admits only one pass and coverage matters more, choose an unvisited alternative. A separate [restart test](benchmarks/system/tests/test_sequence.py) exercises 36 decisions, six resumptions, cycles, stale proofs, repeated content and interrupted publication.

## Audit evidence before delivery

Use a receipt you saved separately. This check is read-only. It verifies
the event chain and hashes each referenced file once. The result uses
check IDs, event numbers and one-based evidence positions. It leaves out
paths, notes, file contents and version labels. Keep the report private.

```bash
python -m rigorml auto track audit "$P" --head-file "$H"
python -m rigorml auto track audit "$P" --head-file "$H" --history \
  --commit "$(git rev-parse HEAD)" --require-complete
```

The first command checks the current evidence, even during ongoing work.
The second is a strict option for a project that uses one Git repository.

- `--history` includes superseded evidence. Reusing an output path can make
  an earlier event unverifiable. Prefer immutable artifact directories.
- `--commit` takes a full Git SHA-1 from the local checkout. It requires each
  passed decision to have a resolvable commit at or before that revision.
  Record it with `attempt --version "$(git rev-parse HEAD)"`. A later manual
  record has its own evidence and does not inherit the previous version.
  Shallow clones can lack necessary history. Git ancestry alone cannot
  prove which code actually ran. Pin the environment and evaluator too.
- `--require-complete` also fails when checks are still open. Without it,
  `ok` can be true while `complete` is false. A failed evidence check exits
  with code 1. Inspect the event and recover its original file or record
  a fresh experiment. Keep the old history intact.

Check whether the artifacts actually support each conclusion before
shipping. A valid hash only establishes byte equality.
