"""Settlement attribution must preserve the exposure and the missing denominator."""

import argparse
import contextlib
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest

from ml_system.auto import execution_audit as ea


EXAMPLE = Path(__file__).resolve().parents[1] / "auto/execution/example.json"


def example():
    return json.loads(EXAMPLE.read_bytes())


class ExecutionAudit(unittest.TestCase):
    def test_inventory_and_cash(self):
        data = example()
        out = ea.audit(data)
        inv = out["inventory"]
        self.assertAlmostEqual(out["supplied_complete_net"], -0.77)
        self.assertAlmostEqual(inv["settled_paired_net"], 0.16)
        self.assertAlmostEqual(inv["settled_residual_net"], -0.93)
        self.assertAlmostEqual(inv["without_best_market"], -0.93)
        self.assertAlmostEqual(inv["worst_leave_one_block_out"], -0.93)
        self.assertIn("profitable_pairs_hide_total_loss", out["warnings"])
        self.assertEqual(out["first_unit_vs_cap"]["moved_out"], {"no_fill": 1})
        t = out["settled_attribution"]
        self.assertAlmostEqual(
            t["gross_forecast_edge"]
            + t["price_vs_reference"]
            - t["fees"]
            + t["outcome_residual"],
            -0.77,
        )
        self.assertFalse(out["live_authority"])
        data["rows"].reverse()
        self.assertEqual(ea.audit(data), out)

    def test_unsettled_asymmetric_pair_and_partial(self):
        d = example()
        a, b, c, _ = d["rows"]
        a.update(winner=None, shares=3)
        b.update(winner=None)
        r = ea.audit(d)
        inv = r["inventory"]
        self.assertIsNone(r["supplied_complete_net"])
        self.assertAlmostEqual(inv["filled_net_lower"], -0.77)
        self.assertAlmostEqual(inv["filled_net_upper"], 0.23)
        self.assertAlmostEqual(inv["paired_net_all_fills"], 0.46)
        self.assertEqual(r["settled_attribution"]["fills"], 1)
        self.assertAlmostEqual(inv["settled_net"], -0.93)
        self.assertEqual(r["quality"]["filled"]["resolved"], 1)

    def test_missing_and_no_fill_are_distinct(self):
        for state in ("missing_depth", "unknown", "no_fill", "local_block"):
            d = example()
            r = d["rows"][-1]
            r.update(state=state, arrival_unit_cost=None)
            d.update(rows=[r], expected_count=1)
            out = ea.audit(d)
            self.assertEqual(
                out["supplied_complete_net"],
                None if state in ("missing_depth", "unknown") else 0,
            )
            self.assertIsNone(out["settled_attribution"])
            self.assertIsNone(out["inventory"]["filled_net_lower"])
            self.assertEqual(out["first_unit_vs_cap"]["missing_price"], {state: 1})

    def test_selection_reversal_and_leave_block_out(self):
        d = example()
        a, _, b, c = d["rows"]
        a.update(forecast=0.1, reference=0.5, shares=20)
        b.update(forecast=0, reference=0.95)
        c.update(forecast=1, reference=0)
        d.update(rows=[a, b, c], expected_count=3)
        out = ea.audit(d)
        self.assertIn("brier_rank_reverses_on_fills", out["warnings"])
        self.assertIn("brier_rank_reverses_by_shares", out["warnings"])
        self.assertIn("net_depends_on_best_market", out["warnings"])
        self.assertAlmostEqual(
            out["quality"]["filled"]["brier_delta"], (0.56 - 0.95**2) / 2
        )
        stats = out["quality"]["filled_leave_one_block_out"]
        self.assertAlmostEqual(stats["share_brier_delta_range"][0], -(0.95**2))
        self.assertAlmostEqual(stats["share_brier_delta_range"][1], 0.56)

    def test_ledger_and_inventory_scope(self):
        d = example()
        a = d["rows"][0]
        a.update(ledger_net=1.1, available_ms=10, decision_ms=10, resolved_ms=20)
        d.update(mode="ledger", scope="fills_only", expected_count=1, rows=[a])
        r = ea.audit(d)
        self.assertEqual(r["clock_checks"], 1)
        self.assertIsNone(r["supplied_complete_net"])
        self.assertEqual(r["settled_attribution"]["ledger_net_checks"], 1)
        a.update(ledger_net=1.2)
        with self.assertRaises(ValueError):
            ea.audit(d)

    def test_bad_rows(self):
        for change in (
            dict(id="b"),
            dict(state="unknown"),
            dict(winner=1),
            dict(block="split"),
            dict(shares=True),
            dict(reference=float("nan")),
            dict(forecast=-0.1),
            dict(principal=2.1),
            dict(fee=-0.1),
            dict(side=True),
            dict(available_ms=15, decision_ms=14, resolved_ms=20),
            dict(available_ms=11, decision_ms=14, resolved_ms=14),
            dict(cap=None),
            dict(ledger_net=1.1),
            dict(undocumented=2),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                d = example()
                d["rows"][0].update(change)
                ea.audit(d)
        for change in (
            dict(scope="fills_only"),
            dict(expected_count=3),
            dict(mode="live"),
        ):
            with self.assertRaises(ValueError):
                ea.audit(dict(example(), **change))

    def test_cli_receipt_and_private_ids(self):
        raw = EXAMPLE.read_bytes().replace(b'"early"', b'"sensitive"')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "private.json"
            path.write_bytes(raw)
            args = argparse.Namespace(file=path, expect=sha256(raw).hexdigest())
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                ea.main(args)
            self.assertNotIn("sensitive", buf.getvalue())
            self.assertEqual(json.loads(buf.getvalue())["input_sha256"], args.expect)
            path.write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                ea.main(args)
            path.write_text('{"scope":"x","scope":"y"}')
            args.expect = None
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                ea.main(args)
