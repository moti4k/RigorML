import unittest

import pandas as pd

from examples.research.paired_quotes import audit, pair


def fixture(ask):
    frame = pd.DataFrame({"start": [300] * 4, "offset": [10000, 20000, 30000, 40000]})
    for key in ("obs", "in", "slow_in"):
        for name, value in dict(age=0, b=ask-.01, a=ask, az=10).items():
            frame[key + "_" + name] = value
    return frame


class PairedQuotes(unittest.TestCase):
    def test_partition_of_delayed_signals(self):
        up, down = fixture(.48), fixture(.47)
        down.loc[0, "in_age"] = 501
        down.loc[1, "in_az"] = 4
        up.loc[2, "in_a"] = .57
        r = audit(pair(up, down))
        self.assertEqual(r["after_fee"], 4)
        for part in ["unknown", "too_small", "gone", "persists"]:
            self.assertEqual(r["after_fee_500ms_" + part], 1)
        self.assertEqual(r["after_fee_1000ms_persists"], 4)
        self.assertEqual(audit(pair(up, down), fee=.2)["after_fee"], 0)

    def test_missing_and_duplicate_keys(self):
        x, y = fixture(.48), fixture(.53)
        r = audit(pair(x.iloc[:3], y.iloc[1:]))
        self.assertEqual((r["up_only"], r["down_only"], r["fresh"]), (1, 1, 2))
        self.assertEqual(r["mirrored_at_same_time"], 2)
        self.assertEqual(r["gross"], 0)
        with self.assertRaises(ValueError):
            pair(x, pd.concat([y, y]))
        with self.assertRaises(ValueError):
            audit(pair(x, y), size=float("nan"))

    def test_future_changes_do_not_change_signals(self):
        x, y = fixture(.48), fixture(.51)
        before = audit(pair(x, y))
        y["slow_in_age"] = float("nan")
        y["in_a"] = .8
        after = audit(pair(x, y))
        self.assertEqual(before["gross"], 4)
        self.assertEqual(before["after_fee"], 0)
        for key in ("fresh", "gross", "after_fee", "size_ok"):
            self.assertEqual(before[key], after[key])



class Episodes(unittest.TestCase):
    @staticmethod
    def feed(asset, *rows):
        records = [dict(asset=asset, start=t // 300000 * 300, ts=t, a=p, b=p-.01,
                        az=10., bs=10., ad=10., bd=10.) for t, p in rows]
        return pd.DataFrame(records)

    def test_return_is_not_continuity(self):
        from examples.research.quote_episodes import episodes
        up = self.feed(1, (0, .45), (20, .58), (40, .45))
        down = self.feed(2, (0, .45), (40, .45))
        r = episodes(up, down, fee=.05)
        self.assertEqual(r["episodes"], 2)
        self.assertEqual(r["50_limits"], 2)
        self.assertEqual(r["50_continuous"], 1)
        self.assertEqual(r["50_continuous_refreshed_limits"], 0)
        self.assertEqual(r["10_continuous"], 2)

    def test_ambiguity_expiry_and_boundary(self):
        from examples.research.quote_episodes import episodes
        for times in [[0, 501], [299999, 300000]]:
            u, d = [self.feed(a, *[(t, .45) for t in times]) for a in (1, 2)]
            r = episodes(u, d, fee=0)
            self.assertEqual(r["episodes"], 2)
            self.assertEqual(r["1000_known"], int(times[0] == 0))
            self.assertEqual(r["1000_continuous"], 0)
        u = self.feed(1, (0, .42), (10, .45), (10, .48), (100, .45))
        d = self.feed(2, (0, .46))
        r = episodes(u, d, fee=0)
        self.assertEqual(r["episodes"], 2)
        self.assertEqual(r["10_known"], 1)
        self.assertEqual(r["100_continuous"], 1)
        with self.assertRaises(ValueError):
            episodes(u, u, fee=.05)

    def test_chart_can_hide_both_loss_and_recovery(self):
        from examples.research.quote_episodes import episodes
        up = self.feed(1, (0, .45), (50, .59), (250, .59), (300, .45))
        down = self.feed(2, (0, .45), (300, .45))
        r = episodes(up, down, fee=.05, chart_ms=250)
        self.assertEqual(r["chart_signals"], 1)
        self.assertEqual(r["chart_100_overcount"], 1)
        self.assertEqual(r["chart_100_updated_reported"], 0)
        self.assertEqual(r["chart_500_missed"], 1)
        self.assertEqual(r["chart_500_raw"], 1)
        with self.assertRaises(ValueError):
            episodes(up, down, fee=0, chart_ms=0)
