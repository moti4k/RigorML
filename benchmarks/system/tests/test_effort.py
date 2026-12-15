"""Additional compute must preserve budget, holdouts, replay and queue ownership."""

from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks.system.tests.test_auto import CARD, TABLE, fixture
from examples.arena.make import example
from ml_system.arena import budget, bundle, decision, workflow
from ml_system.auto import project
from ml_system.deep_eda.design import Design

if find_spec("psutil"):
    from ml_system.studio import pilot, relay, route, runtime


class EffortTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_bounds_and_priority(self):
        self.assertEqual(budget.allocation(TABLE, "adaptive", "fast")["ordinary"], 1)
        self.assertEqual(budget.allocation(TABLE, "adaptive", "quality", 3)["ordinary"], 2)
        for card, policy, mode, workers in (
            (TABLE, "adaptive", "quality", 4), (TABLE, "strong", "quality", 1),
            (TABLE, "direct", "fast", 1), (TABLE, "adaptive", "fast", 2),
            (dict(TABLE, specialist=True, trials=3), "adaptive", "quality", 1),
            (CARD, "fixed", "fast", 1), (CARD, "fixed", "quality", 2),
        ):
            with self.assertRaises(ValueError):
                budget.allocation(card, policy, mode, workers)
        groups = dict(a=[1], b=[2])
        rows = [dict(branch="a", seconds=100, gain_vs_parent=.02, different=True),
                dict(branch="b", seconds=1, gain_vs_parent=.019, different=True)]
        self.assertEqual(decision.choose(groups, rows, "adaptive"), "b")
        self.assertEqual(decision.choose(groups, rows, "adaptive", quality=True), "a")

    def test_quality_replay_parallel_and_unseen_label_invariance(self):
        frame = example()
        d = Design(frame, bundle.contract(TABLE))
        records = []
        for n in (1, 2):
            if n == 2:
                frame.loc[d.audit, "defect"] = 1 - frame.loc[d.audit, "defect"]
            path = self.root / f"{n}.csv"
            frame.to_csv(path, index=False)
            root = self.root / str(n)
            ticket = project.freeze(root, path, TABLE, effort="quality", fit_workers=n, review=False)
            out = project.verify(root, path, TABLE, ticket)
            self.assertTrue(np.isfinite(out["score"]))
            row = json.loads((root / "arena/decision.json").read_bytes())["decision"]
            extra = row["effort"]
            self.assertEqual(extra["fold_fits"], 6)
            self.assertAlmostEqual(sum(r["weight"] for r in extra["weights"]), 1)
            self.assertLessEqual(len(extra["weights"]), 3)
            self.assertLessEqual(len(row["trials"])+3, TABLE["trials"])
            self.assertIn("oof-ensemble", row["check_signatures"])
            with np.load(root / "arena/forecasts.npz") as f:
                records.append((row["chosen"], extra["weights"], f["oof-ensemble"], f["selected"]))
        self.assertEqual(records[0][:2], records[1][:2])
        for i in (2, 3):
            np.testing.assert_allclose(records[0][i], records[1][i], atol=1e-10)

    def test_reserve_keeps_the_starter(self):
        path = self.root / "train.csv"
        example().to_csv(path, index=False)
        root = self.root / "freeze"
        with patch("ml_system.arena.effort.monotonic", return_value=1e15):
            workflow.freeze(root, path, dict(TABLE, trials=3), effort="quality")
        d = json.loads((root / "decision.json").read_bytes())["decision"]
        self.assertEqual(d["effort"]["status"], "search-reserve")
        self.assertEqual(d["effort"]["fold_fits"], 0)
        self.assertEqual(d["chosen"], d["strong"])

    @unittest.skipUnless(find_spec("pyarrow"), "Needs Parquet")
    def test_market_uses_only_training_suffixes(self):
        path = self.root / "market.parquet"
        fixture().to_parquet(path, index=False)
        root = self.root / "study"
        digest = project.freeze(root, path, CARD, effort="quality", review=False)
        choice = json.loads((root / "choice.json").read_bytes())
        windows = choice["detail"]["windows"]
        self.assertEqual([w["sessions"] for w in windows], [3, 2, 1])
        self.assertTrue(windows[0]["trained"])
        self.assertFalse(windows[-1]["trained"])
        self.assertEqual(choice["card"], CARD)
        project.verify(root, path, CARD, digest)


@unittest.skipUnless(find_spec("psutil"), "Studio is optional")
class PlacementTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.local, self.peer = [runtime.dbdir(Path(temp.name) / p) for p in ("a", "b")]
        path = self.local / "digits.csv"
        path.write_text("digit,pixel\n0,0\n")
        self.options = dict(automatic=True, csv=path, card=runtime.ROOT / "examples/research/digits.json")
        self.host = dict(cores=16, cpu=8, ram=32, available=24, gpus=[], free=10)
        self.tickets = []
        for home, count in ((self.local, 1), (self.peer, 3)):
            key = runtime.register(home, "digits", runtime.request(count, 5), **self.options,
                                   defer=True, effort="quality")
            self.tickets.append(relay.ticket(home, key))

    def test_atomic_switch(self):
        with self.assertRaises(ValueError):
            runtime.arrange(self.local, self.tickets[0][:12], "fast")
        key = runtime.register(self.peer, "digits", runtime.request(3, 1), **self.options, hold=True)
        runtime.arrange(self.peer, key, "quality")
        j = next(j for j in runtime.snapshot(self.peer)["jobs"] if j["id"] == key)
        self.assertEqual(j["effort"]["workers"], 1)
        self.assertIsNone(runtime.claim(self.peer, self.host))
        runtime.arrange(self.peer, key, "release")
        self.assertEqual(runtime.claim(self.peer, self.host), key)
        with self.assertRaises(ValueError):
            runtime.arrange(self.peer, key, "fast")

    def test_route_requires_matching_jobs(self):
        a = dict(blocked="", binding="abc", queue=0, workers=1, estimate=None)
        with self.assertRaises(ValueError):
            route.select(a, dict(a, binding="def"))
        self.assertEqual(route.select(a, dict(a, workers=3)), "peer")
        self.assertEqual(route.select(a, dict(a, blocked="No worker")), "local")
        self.assertEqual(route.select(dict(a, estimate=1), dict(a, estimate=3, workers=3)), "local")
        with self.assertRaises(ValueError):
            route.select(dict(a, blocked="CPU"), dict(a, blocked="RAM"))

    def interrupted(self, placement):
        peer = self.tickets[1]
        dropped = []

        def call(action, **extra):
            if action == "offer":
                return route.offer(self.peer, peer)
            answer = route.commit(self.peer, peer, **extra)
            if not dropped:
                dropped.append(True)
                raise ConnectionError("Lost acknowledgement")
            return answer

        for home in (self.local, self.peer):
            with runtime.connect(home) as db:
                import time
                db.execute("INSERT INTO workers VALUES (?,?)", ("ready", time.time()))
        if placement == "local":
            runtime.settings(self.peer, paused=True)
        args = (self.local, *self.tickets, "trusted", call)
        with patch.object(runtime, "sample", return_value=self.host):
            with self.assertRaises(ConnectionError):
                route.place(*args)
        self.assertIsNone(runtime.claim(self.local, self.host))
        runtime.settings(self.peer, paused=False)
        for _ in range(2):
            self.assertEqual(route.place(*args)["assigned"], placement)
        for which, home, ticket in zip(("local", "peer"), (self.local, self.peer), self.tickets):
            if which == placement:
                self.assertEqual(runtime.claim(home, self.host), ticket[:12])
            else:
                self.assertIsNone(runtime.claim(home, self.host))
                with self.assertRaises(ValueError):
                    runtime.arrange(home, ticket[:12], "release")
                with self.assertRaises(ValueError):
                    relay.respond(home, ticket, "release")
        self.assertEqual(route.place(*args)["assigned"], placement)
        for home in (self.local, self.peer):
            self.assertIsNone(runtime.claim(home, self.host))

    def test_lost_release(self):
        self.interrupted("peer")

    def test_lost_park(self):
        self.interrupted("local")

    def test_vram_headroom_and_stop(self):
        with patch.object(pilot, "CudaProbe") as gpu:
            gpu.return_value.limit = 2.
            gpu.return_value.check.side_effect = lambda: 1. if factory.batch == 8 else 1.9

            def factory(batch, probing):
                factory.batch = batch
                return lambda step: 1. / batch

            _, report = pilot.fit(factory, [8, 32], steps=5, seconds=100, goal="minimize",
                                  ram_gib=10, cuda=True)
            self.assertEqual(report["batch"], 8)
            self.assertEqual(report["actual_vram_gib"], 1.)
        with patch.dict("os.environ", RIGORML_VRAM_GIB="2"):
            import sys
            from unittest.mock import MagicMock
            torch = MagicMock()
            torch.cuda.device_count.return_value = 1
            torch.cuda.max_memory_reserved.return_value = 3 * pilot.GIB
            with patch.dict(sys.modules, torch=torch):
                with self.assertRaises(pilot.BudgetExceeded):
                    pilot.CudaProbe().check()


class ArchiveTests(unittest.TestCase):
    def test_matched_receipts_and_denominators(self):
        from hashlib import sha256
        from collections import Counter
        from collections import defaultdict

        folder = Path(__file__).parents[1] / "auto/effort"
        locks = folder / "locks"
        for file, key, count in (("results", "frozen", 53), ("extra-results", "extra-frozen", 53),
                                 ("market-results", "market", 8)):
            doc = json.loads((folder / (file+".json")).read_bytes())
            self.assertEqual(doc["receipt"], sha256((locks / (key+".json")).read_bytes()).hexdigest())
            self.assertEqual(len(doc["cases"]), count)
        primary = json.loads((folder / "results.json").read_bytes())["cases"]
        more = json.loads((folder / "extra-results.json").read_bytes())["cases"]
        for column, counts in [("quality", (6, 17, 4)), ("extra", (6, 18, 3))]:
            delta = defaultdict(list)
            for x, y in zip(primary, more):
                self.assertEqual((x["name"], x["seed"]), (y["name"], y["seed"]))
                alt = y if column == "extra" else x["arms"][column]
                delta[x["name"]].append(x["arms"]["card"]["loss"] - alt["loss"])
            scores = Counter(int(np.sign(v)) if abs(v) > 1e-10 else 0 for v in map(np.mean, delta.values()))
            self.assertEqual(tuple(scores[s] for s in (1, 0, -1)), counts)
        for row in json.loads((folder / "cuda-results.json").read_bytes()):
            path = locks / f"gpu-{row['seed']}-{row['goal']}" / "frozen.json"
            self.assertEqual(row["receipt"], sha256(path.read_bytes()).hexdigest())
            frozen = json.loads(path.read_bytes())
            self.assertEqual(row["batch"], frozen["report"]["batch"])
            self.assertEqual(row["actual_vram_gib"], frozen["report"]["actual_vram_gib"])

    def test_followup_receipts(self):
        from hashlib import sha256
        from benchmarks.system.auto.effort import transfer

        folder = transfer.HERE
        original = json.loads((folder / "transfer-results.json").read_bytes())
        replay = json.loads((folder / "parallel-results.json").read_bytes())
        for data, key in [(original, "transfer"), (replay, "parallel")]:
            frozen = (folder / f"locks/{key}.json").read_bytes()
            self.assertEqual(data["receipt"], sha256(frozen).hexdigest())
            self.assertEqual(len(data["results"]), 23)
            self.assertEqual(transfer.compare(data["results"]), (8, 4, 0))
            for lock, item in zip(json.loads(frozen)["cases"], data["results"], strict=True):
                self.assertEqual(lock["task"], [item["task"], item["seed"]])
                self.assertEqual(set(lock["arms"]), set(item) - {"task", "seed"})
        self.assertEqual(original["results"], replay["results"])
