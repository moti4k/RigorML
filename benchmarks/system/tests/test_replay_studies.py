import unittest

import numpy as np
import pandas as pd

from benchmarks.system import connectome_grade as cg, flow_replay as flow


class PilotTests(unittest.TestCase):
    def test_pooled_pearson(self):
        rng = np.random.default_rng(42)
        y = rng.normal(0,4,(10,163,2))
        pred = .6*y+rng.normal(size=y.shape)
        mask = rng.random(y.shape[:2]) > .66
        stats = cg.moments(y,pred,mask)
        a,b = (np.clip(x[mask].astype("f"),-2,2).astype(float) for x in (y,pred))
        w = abs(a)
        a -= np.average(a,weights=w,axis=0)
        b -= np.average(b,weights=w,axis=0)
        ratio = (w*a*b).sum(axis=0)/np.sqrt((w*a*a).sum(axis=0)*(w*b*b).sum(axis=0))
        np.testing.assert_allclose(cg.wp(stats)["targets"],ratio,rtol=1e-12)
        paired = cg.compare(stats,stats,np.arange(10)%2)
        self.assertEqual(paired["interval"],[0.,0.])
        self.assertEqual(cg.wp(cg.moments(y,pred*0,mask))["wp"],0.)
        pred[-1] = np.nan
        with self.assertRaises(ValueError):
            cg.moments(y,pred,mask)

    def test_duplicate_component_rejected(self):
        rows = [{"fold":0, "source":"train", "component":["train",3]}]*96
        with self.assertRaisesRegex(ValueError,"component"):
            cg.check_split({"train":rows},0,set())

    def test_no_same_time_or_delayed_feedback(self):
        times = np.arange(10)*10
        y = np.arange(10)%2
        old = flow.histories(times,y,30)
        y[3:] = 1-y[3:]
        new = flow.histories(times,y,30)
        np.testing.assert_array_equal(old[:6],new[:6])
        self.assertFalse(np.array_equal(old[6],new[6]))
        with self.assertRaises(ValueError):
            flow.histories(times*0,y,1)

    def test_active_cohort_fixed_before_followup(self):
        base = pd.DataFrame(dict(taker_address=np.repeat(["a","b","late"],12),
                second=list(np.arange(12)*3600)*2+list(np.arange(12)*3600+50000),
                buy=np.tile([0,1,1,0],9)))
        obj = flow.evaluate(base,18000,60,top=2)
        self.assertEqual(obj["fit"],10)
        self.assertEqual(obj["test"],12)
        self.assertEqual(obj["retained"],2)

    def test_scheduled_features_are_blind_to_the_latest_minute(self):
        from benchmarks.system.flow_grid import grid
        ticks = np.array([3,5,50,59,80,100,159,165])
        y = np.arange(len(ticks)) % 2
        past = grid(ticks,y,np.array([100,160]))
        y[2:] = 1-y[2:]
        after = grid(ticks,y,np.array([100,160]))
        self.assertNotEqual(past.buy.iloc[0],after.buy.iloc[0])
        pd.testing.assert_series_equal(past.drop(columns="buy").iloc[0],after.drop(columns="buy").iloc[0])
        self.assertEqual(list(past.total),[2,6])
