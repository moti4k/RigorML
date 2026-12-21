"""Finite joint-null check for the optional block sign diagnostic."""

from itertools import product
import json

from ml_system.auto import shortlist


def check():
    gains = [
        [1, 2, -1, 1, 1, -1, 1, 1],
        [1, -1, 1, 1, -2, 2, 1, -1],
        [2, 1, -1, 1, 2, 1, -2, -1],
        [-1, -1, 1, 1, -1, 1, 2, 2],
    ]
    global_hits, separate_hits = 0, 0
    for signs in product([-1, 1], repeat=8):
        panel = [[s * v for s, v in zip(signs, row)] for row in gains]
        adjusted = shortlist._signs(panel)["global_p"]
        naive = min(shortlist._signs([row])["global_p"] for row in panel)
        if adjusted < naive:
            raise ValueError("Joint reference should include every single comparison")
        global_hits += int(adjusted <= 0.05)
        separate_hits += int(naive <= 0.05)
    return dict(
        blocks=8,
        signs=256,
        challengers=4,
        threshold=0.05,
        global_rejections=global_hits,
        uncorrected_any=separate_hits,
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
