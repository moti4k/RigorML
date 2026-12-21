import unittest

import numpy as np

from ml_system.auto.innovation import aligned_innovation


class InnovationTests(unittest.TestCase):
    def setUp(self):
        self.clocks = dict(
            observed_ms=[0, 5], available_ms=[6, 7], decision_ms=[10, 10], scale_ms=5
        )

    def test_age_and_common_shift(self):
        x = aligned_innovation([0.8, 0.8], [0.5, 0.5], [0.5, 0.2], **self.clocks)
        np.testing.assert_allclose(x.surprise, np.log(4))
        np.testing.assert_allclose(x.age_adjusted, np.log(4) * np.array([1 / 3, 1 / 2]))
        np.testing.assert_allclose(x.unit_update, [0.8, 0.5])

    def test_null_or_complement(self):
        x = aligned_innovation([0.8, 0.3], [0.8, 0.3], [0.1, 0.4], **self.clocks)
        np.testing.assert_allclose(x.unit_update, [0.1, 0.4])
        a = aligned_innovation([0, 0.6], [0.1, 0.4], [0.4, 0.8], **self.clocks)
        b = aligned_innovation([1, 0.4], [0.9, 0.6], [0.6, 0.2], **self.clocks)
        np.testing.assert_allclose(a.unit_update, 1 - b.unit_update)
        np.testing.assert_allclose(a.age_adjusted, -b.age_adjusted)

    def test_reject_future_leg_or_invalid_input(self):
        for delta in [
            dict(available_ms=[8, 11]),
            dict(observed_ms=[8, 4]),
            dict(decision_ms=[2.5, 9]),
            dict(clip=0),
            dict(scale_ms=0),
        ]:
            with self.assertRaises(ValueError):
                aligned_innovation(
                    [0.4, 0.4], [0.1, 0.2], [0.4, 0.3], **dict(self.clocks, **delta)
                )
        for p in ([0.3], [np.nan, 0.5], [-1, 0.5]):
            with self.assertRaises(ValueError):
                aligned_innovation(p, [0.1, 0.2], [0.1, 0.2], **self.clocks)
