"""Paired acquisition, independent implementation clues and transport across time."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from benchmarks.system.auto.acquisition import m5, study, transfer
from ml_system.auto import augment, knowledge, omissions, pilot, seasonal, sources, temporal
from ml_system.auto.seal import save, sha


class Acquisition(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.card = dict(
            domain="forecast",
            contract=dict(target="y", metric="rmse", split="time"),
            source_inventory=dict(
                peer=dict(columns=["v"], rights="permitted", clock="on_time", basis="PRIVATE_TEST")
            ),
            pilot=dict(role="peer", features=["x"], split_at=420, stress=3, max_age=5, block=8),
        )

    def test_metadata_is_explicit_untrusted_and_public_only(self):
        from argparse import Namespace
        from io import BytesIO, StringIO
        from contextlib import redirect_stdout
        from urllib.parse import parse_qs, urlsplit
        from unittest.mock import patch
        from ml_system.auto import datasets

        private = self.root / "private.csv"
        private.write_text("hidden_feature,never_send")
        spec = self.root / "private.json"
        save(spec, self.card)
        args = Namespace(input=private, card=spec, public_query="rental demand", mode="blind")
        row = dict(
            id="10.12345/test",
            attributes=dict(
                types=dict(resourceTypeGeneral="Dataset"),
                titles=[dict(title="Example")],
                publisher="Example",
                publicationYear=2020,
                rightsList=[dict(rightsIdentifier="cc-by")],
            ),
        )
        body = json.dumps(dict(data=[row, dict(row, id="10.12345/test.v2"), None])).encode()
        with patch.object(datasets, "urlopen", return_value=BytesIO(body)) as request:
            for mode in ["offline", "blind"]:
                args.mode = mode
                with self.assertRaises(ValueError):
                    sources.main(args)
            with self.assertRaises(ValueError):
                datasets.lookup("local/private")
            request.assert_not_called()
            args.mode = "open"
            out = StringIO()
            with redirect_stdout(out):
                sources.main(args)
            request.assert_called_once()
            wire = request.call_args.args[0]
            self.assertIsNone(wire.data)
            self.assertEqual(
                parse_qs(urlsplit(wire.full_url).query)["query"], ['titles.title:"rental demand"']
            )
            reply = json.loads(out.getvalue())
            for value in ["hidden_feature", "never_send", "PRIVATE_TEST", "private.csv"]:
                self.assertNotIn(value, wire.full_url + str(wire.headers) + out.getvalue())
            self.assertEqual(len(reply["datasets"]["items"]), 1)
            self.assertEqual(reply["datasets"]["items"][0]["rights"], "unknown")
        with patch.object(datasets, "urlopen", side_effect=TimeoutError):
            self.assertEqual(datasets.lookup("rental demand")["status"], "unavailable")

    def test_inventory(self):
        path = self.root / "test.csv.gz"
        with gzip.open(path, "wt") as f:
            f.write("decision,ask,bid,ask_size,bid_size,peer_price,y\n")
        header = sources.names(path)
        view = sources.plan(dict(domain="market", goal="Polymarket Solana"), header, mode="open")
        by = {p["role"]: p for p in view["proposals"]}
        self.assertEqual(by["book"]["match"], "hint")
        self.assertEqual(by["book"]["action"], "verify_existing")
        for role in ["posts", "peer", "resolution", "chain", "fills"]:
            self.assertIn(role, by)
        self.assertEqual(by["depth"]["action"], "investigate")
        self.assertTrue(view["advice_only"])
        blind = sources.plan(self.card, ["x", "y"], mode="blind")
        self.assertIsNone(blind["hypothesis"])
        self.assertEqual([p["role"] for p in blind["proposals"]], ["peer"])
        self.assertEqual(blind["proposals"][0]["match"], "incomplete")
        self.assertNotIn("PRIVATE_TEST", json.dumps(blind))
        self.assertEqual(
            sources.inventory(dict(contract={"target": "peer_price"}), header)["peer"]["match"],
            "unmapped",
        )

    def test_access_and_failure_triggers(self):
        cfg = self.card["source_inventory"]["peer"]

        def action():
            return next(
                p["action"]
                for p in sources.plan(self.card, ["v"])["proposals"]
                if p["role"] == "peer"
            )

        self.assertEqual(action(), "local_ablation")
        cfg.update(cost=20)
        self.assertEqual(action(), "request_approval")
        cfg.update(rights="denied")
        self.assertEqual(action(), "exclude")
        cfg.update(rights="permitted", cost=0, clock="late")
        self.assertEqual(action(), "delay_or_exclude")
        cfg.update(clock="scenario")
        self.assertEqual(action(), "simulation_only")
        cfg.pop("basis")
        with self.assertRaises(ValueError):
            action()
        for bad in [
            dict(cost=True),
            dict(cost=float("nan")),
            dict(columns=["y"]),
            dict(columns=["v", "v"]),
        ]:
            with self.assertRaises(ValueError):
                sources.plan(
                    dict(
                        domain="general", contract=dict(target="y"), source_inventory=dict(peer=bad)
                    )
                )
        evidence = dict(partition="development", loss_share=0.7, missing=True, late_decay=True)
        view = sources.plan(dict(domain="image"), error=evidence)
        self.assertEqual(view["hypothesis"]["role"], "labels")
        self.assertEqual(len(view["signals"]), 3)
        with self.assertRaises(ValueError):
            sources.plan(dict(domain="text"), error=dict(evidence, partition="audit"))

    def test_new_role(self):
        c = dict(
            self.card,
            extra_sources=dict(
                events=dict(mechanism="Footfall", sample="Gates", control="Other days")
            ),
        )
        self.assertEqual(sources.plan(c, ["v"])["hypothesis"]["role"], "events")
        self.assertEqual(sources.inventory(c, ["events"])["events"]["match"], "unmapped")
        with self.assertRaises(ValueError):
            sources.plan(dict(self.card, extra_sources={"peer": c["extra_sources"]["events"]}))

    def test_event_and_receipt(self):
        t = np.arange(10)
        e, r = [3, 1, 3, 2], [4, 2, 6, 5]
        ix = augment.align(t, e, r, max_age=4)
        self.assertEqual(ix.tolist(), [-1, -1, 1, 1, 0, 0, 2, 2, -1, -1])
        self.assertEqual(
            augment.align(t, e, r, max_age=4, lag=2).tolist(), [-1, -1, -1, -1, 1, 1, 0, 0, -1, -1]
        )
        for ev, rc in [([1, 1], [2, 2]), ([2], [1]), ([0.1], [1])]:
            with self.assertRaises(ValueError):
                augment.align(t, ev, rc, max_age=1)

    def test_joint_blocks(self):
        a = np.arange(50.0)[:, None]
        b = a * 0.75
        test = augment.paired(a, b, block=10, draws=500)
        many = augment.paired(np.tile(a, (1, 15)), np.tile(b, (1, 15)), block=10, draws=500)
        np.testing.assert_allclose(test["interval"], many["interval"])
        self.assertGreater(test["interval"][0], 0)
        with self.assertRaises(ValueError):
            augment.paired(a, b, block=13)
        b[4] = np.nan
        with self.assertRaises(ValueError):
            augment.paired(a, b, block=10)

    def test_lag_and_gaps(self):
        x = np.random.default_rng(42).standard_normal(700)
        t = np.arange(len(x))
        y = np.roll(x, 5)
        view = temporal.analyze(x, y, t)
        self.assertEqual(view["lag"]["ticks"], 5)
        self.assertTrue(view["lag"]["same_sign"])
        self.assertLess(view["lag"]["p_holm"], 0.05)
        sparse = temporal.analyze(x, y, t * 2)
        self.assertEqual(sparse["rows"], 1)
        self.assertIn("insufficient", sparse["status"])

    def sample(self):
        rng = np.random.default_rng(41)
        t = np.arange(650)
        v = rng.normal(size=len(t))
        local = pd.DataFrame(
            dict(
                decision=t,
                label_ready=t + 3,
                x=rng.normal(size=len(t)),
                y=v + rng.normal(0, 0.1, len(t)),
            )
        )
        side = pd.DataFrame(dict(event=t, receipt=t, v=v))
        data, feed = self.root / "base.csv", self.root / "feed.csv"
        local.to_csv(data, index=False)
        side.to_csv(feed, index=False)
        return data, feed, local, side

    def test_known_answers_and_causality(self):
        data, feed, local, side = self.sample()
        bank, ids, report = pilot.prepare(data, feed, self.card)
        self.assertEqual(report["rows"]["purged"], 3)
        local.loc[417:, "y"] += 500
        local.to_csv(data, index=False)
        after, _, info = pilot.prepare(data, feed, self.card)
        self.assertEqual(report, info)
        side.loc[510:, "v"] -= 500
        side.to_csv(feed, index=False)
        other, _, _ = pilot.prepare(data, feed, self.card)
        for key in bank:
            np.testing.assert_array_equal(bank[key], after[key])
            np.testing.assert_array_equal(bank[key][ids < 510], other[key][ids < 510])
        self.assertFalse(np.array_equal(bank["source"], other["source"]))

    def test_seal(self):
        data, feed, local, side = self.sample()
        out, card = self.root / "pilot", self.root / "card.json"
        self.card["pilot"]["stress"] = 6  # beyond max_age, so there is no delayed feed
        save(card, self.card)
        token = pilot.freeze(out, data, feed, card)

        def run():
            return pilot.assess(out, data, feed, card, token)

        report = run()
        self.assertEqual(report, run())
        self.assertEqual(report["primary"]["rows"], 230)
        self.assertGreater(report["primary"]["interval"][0], 0.4)
        self.assertEqual(report["coverage"]["delayed"], 0)
        self.assertIn("Keep", report["next_test"])
        with self.assertRaises(ValueError):
            pilot.assess(out, data, feed, card, "bad")
        local.iloc[-1, -1] += 1
        local.to_csv(data, index=False)
        with self.assertRaises(ValueError):
            run()

    def test_blocked_roles(self):
        data, feed, _, _ = self.sample()
        for role in ["labels", "fills", "entity", "clock"]:
            card = dict(
                self.card,
                source_inventory={role: self.card["source_inventory"]["peer"]},
                pilot=dict(self.card["pilot"], role=role),
            )
            with self.assertRaises(ValueError):
                pilot.prepare(data, feed, card)
        self.card["source_inventory"]["peer"]["rights"] = "denied"
        with self.assertRaises(ValueError):
            pilot.prepare(data, feed, self.card)

    def test_static_review(self):
        path = self.root / "private.ipynb"
        cells = [
            dict(cell_type="markdown", source=["Early stopping"]),
            dict(
                cell_type="code",
                source=[
                    "raise RuntimeError('private')\n",
                    "fit(early_stopping_rounds=4, objective='tweedie')",
                ],
            ),
            dict(cell_type="code", source="%%sql"),
            dict(cell_type="code", source="if x"),
        ]
        save(path, dict(cells=cells))
        scan = omissions.inspect(path)
        self.assertEqual(scan["skipped"], 1)
        self.assertEqual(scan["unparsed"], [4])
        self.assertEqual(
            [a["comparison"] for a in scan["candidates"]], ["term_found", "review_gap"]
        )
        self.assertNotIn("private", json.dumps(scan))
        self.assertEqual(
            omissions.inspect(path, "Tweedie")["candidates"][-1]["comparison"], "term_found"
        )

    def test_implementation_evidence(self):
        report = knowledge.implementation()
        nodes = {n["id"] for n in report["nodes"]}
        self.assertTrue(all({e["source"], e["target"]} <= nodes for e in report["edges"]))
        measured = [e for e in report["edges"] if e["relation"] == "measured"]
        self.assertEqual(len(measured), 8)
        for e in measured:
            self.assertAlmostEqual(e["control"] - e["candidate"], e["gain"], places=9)
        self.assertEqual(knowledge.implementation(["M5", "air", "ETH"])["nodes"], [])
        folder = study.HERE
        self.assertEqual(
            json.loads((folder / "results.json").read_bytes())["source"], study.stamp()
        )
        inventory = json.loads((folder / "m5.json").read_bytes())
        self.assertEqual(inventory["roster"], sha(m5.FILES))
        self.assertEqual(inventory["scanner"], sha(omissions.__file__))
        record = json.loads((folder / "transfer.json").read_bytes())["source"]
        self.assertEqual(record["program"], sha(transfer.__file__))
        self.assertEqual(record["design"], sha(folder / "TRANSFER.md"))

    def test_transfer_matches_frozen_design_and_does_not_peek(self):
        t = np.arange(1600)
        dates = pd.date_range("2011-01-01", periods=len(t), freq="h")
        f = pd.DataFrame(
            dict(
                cnt=(t % 17) ** 2,
                dteday=dates.normalize(),
                hr=dates.hour,
                temp=t,
                hum=t,
                windspeed=t,
            )
        )
        f = f.drop([800, 1140])
        grid, y, x, features = transfer.prepare(f)
        self.assertTrue(np.isnan(y[800]))
        result = seasonal.transport(np.arange(len(grid)), y, period=168)
        np.testing.assert_allclose(features["abc"], result[["level", "residual", "transport"]])
        f.loc[1200:, ["cnt", "temp", "hum", "windspeed"]] += 100
        _, _, x2, other = transfer.prepare(f)
        np.testing.assert_allclose(x[:1201], x2[:1201])
        for k in features:
            np.testing.assert_allclose(np.asarray(features[k])[:1201], np.asarray(other[k])[:1201])
        with self.assertRaises(ValueError):
            seasonal.transport([0, 2, 3], [1, 2, 3], period=1)
        with self.assertRaises(ValueError):
            seasonal.transport(t, t, period=3, delay=4)
