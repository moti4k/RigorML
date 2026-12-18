import random
import unittest

from ml_system.arena.text_groups import components


class TextGroups(unittest.TestCase):
    def test_normalization_and_chains(self):
        rows = ["Ａ_B", "a b", "c", "a---b", "xy"]
        self.assertEqual(components(rows)["groups"], [0, 0, 2, 0, 4])
        self.assertEqual(
            components(rows, sources=["s", "t", "t", "w", "z"])["groups"],
            [0, 0, 0, 0, 4],
        )
        self.assertEqual(
            components(["abc", "abcd", "bcd"], width=1, threshold=0.75)["groups"],
            [0, 0, 0],
        )

    def test_against_exhaustive(self):
        rng = random.Random(1681)
        for width in (1, 2, 4):
            rows = [
                "".join(rng.choices("abcdefg", k=rng.randrange(4, 17)))
                for _ in range(120)
            ]
            rows.extend([rows[1], rows[2] + "a"])
            grams = [
                {s[i : i + width] for i in range(len(s) - width + 1)} for s in rows
            ]
            for t in (0.25, 0.5, 0.75, 0.9, 1):
                ids = list(range(len(rows)))
                for i, a in enumerate(grams):
                    for j, b in enumerate(grams[:i]):
                        if len(a & b) / len(a | b) >= t:
                            old, new = max(ids[i], ids[j]), min(ids[i], ids[j])
                            ids = [new if x == old else x for x in ids]
                self.assertEqual(
                    components(rows, width=width, threshold=t)["groups"], ids
                )

    def test_bad_rows(self):
        for rows in ([], [".."], [""], [None], "abc"):
            with self.assertRaises(ValueError):
                components(rows)
        for cfg in (
            dict(threshold=0),
            dict(threshold=1.1),
            dict(sources=[]),
            dict(sources=[None]),
            dict(width=0),
        ):
            with self.assertRaises(ValueError):
                components(["text"], **cfg)
