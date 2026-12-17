"""An optional scheduling rule for consecutive development rounds with lower-is-better loss."""

from math import isfinite


class Waves:
    """Keep trying a productive family. Rotate after repeated inconclusive proposals."""

    def __init__(self, *, patience=2, improvement=0.01):
        if type(patience) is not int or patience < 1 or not 0 <= improvement < 1:
            raise ValueError("Check patience and required fractional improvement")
        self.patience = patience
        self.improvement = improvement
        self.history = []
        self.seen = set()
        self.stalls = {}

    def choose(self, proposals):
        """Ordered (trial id, family) pairs. The caller can invent new ones every round."""
        for trial, family in proposals:
            if trial not in self.seen and self.stalls.get(family, 0) < self.patience:
                return trial, family
        return None

    def observe(self, trial, family, incumbent, result):
        check = result["check"]
        if trial in self.seen or trial == incumbent or result["selected"] not in check:
            raise ValueError("Duplicate or unknown trial")
        loss, reference = (float(check[k]["score"]) for k in (trial, incumbent))
        if not all(isfinite(x) and x >= 0 for x in (loss, reference)):
            raise ValueError("Expected finite nonnegative losses")
        progressed = result["selected"] == trial and loss < reference * (
            1 - self.improvement
        )
        self.seen.add(trial)
        count = self.stalls[family] = (
            0 if progressed else self.stalls.get(family, 0) + 1
        )
        self.history.append(
            dict(
                trial=trial,
                family=family,
                previous=incumbent,
                selected=result["selected"],
                loss=loss,
                reference=reference,
                stalls=count,
                rotate=count >= self.patience,
            )
        )
        return self.history[-1]
