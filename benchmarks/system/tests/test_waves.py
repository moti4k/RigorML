import unittest

from ml_system.auto.waves import Waves


class TestWaves(unittest.TestCase):
    def test_rotate_and_continue(self):
        plan = Waves()

        def step(trial, score, selected):
            return plan.observe(
                trial,
                "a",
                "base",
                dict(
                    selected=selected,
                    check={"base": dict(score=1), trial: dict(score=score)},
                ),
            )

        self.assertFalse(step("x", 1.1, "base")["rotate"])
        self.assertEqual(step("y", 0.8, "y")["stalls"], 0)
        self.assertFalse(step("z", 0.999, "z")["rotate"])
        self.assertTrue(step("u", 0.95, "base")["rotate"])
        self.assertEqual(plan.choose([("v", "a"), ("z", "b"), ("w", "b")]), ("w", "b"))
        self.assertIsNone(plan.choose([("v", "a")]))
        with self.assertRaises(ValueError):
            step("x", 1, "base")
        with self.assertRaises(ValueError):
            step("xx", float("nan"), "base")
        self.assertEqual(len(plan.history), 4)
