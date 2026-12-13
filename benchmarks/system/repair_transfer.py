"""Second wave. Freeze new tasks and two opposed deployment policies before opening scores."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import repair_data, repair_first, repair_trial

NEW_SERIES = """Adiac Car ChlorineConcentration CinCECGTorso Computers CricketX ECG5000 Earthquakes
FreezerRegularTrain InsectWingbeatSound LargeKitchenAppliances Meat RefrigerationDevices ScreenType
SmallKitchenAppliances Strawberry ToeSegmentation1 Wine Worms WordSynonyms ACSF1 Crop EOGHorizontalSignal FordA""".split()
NEW_TABLES = [46, 54, 38, 469, 1489, 1494, 1497, 1501, 1480, 1485, 1475, 40975]
NEW = NEW_SERIES + [f"openml-{i}" for i in NEW_TABLES]
POLICY = {"series":"levels_changes", "table":"adaptive"}
RIVAL = {"series":"adaptive", "table":"forest"}


def transfer(root, step, workers, grade_lock=None):
    raw, evidence, out = root / "data", root / "first", root / "trial"
    # Reuse the frozen first-wave implementation. Keep the two task lists separate.
    with patch.object(repair_data, "SERIES", NEW_SERIES), patch.object(repair_data, "TASKS", NEW), \
         patch.object(repair_first, "TASKS", NEW):
        if step == "fetch":
            repair_data.collect(raw)
        elif step == "first":
            repair_first.evaluate(raw, evidence)
        elif step == "lock":
            repair_trial.run(raw, evidence, out, workers)
            receipt = dict(tasks=NEW, policy=POLICY, rival=RIVAL, code=repair_first.digest(Path(__file__)),
                           decisions=repair_first.digest(out/"choices.json"))
            repair_first.write_once(out/"policy.json", receipt)
            print("policy SHA256", repair_first.digest(out/"policy.json"))
        elif step == "grade":
            if not grade_lock or repair_first.digest(out/"policy.json") != grade_lock:
                raise ValueError("Supply the committed decision policy digest")
            lock = json.loads((out/"policy.json").read_text())
            if lock["code"] != repair_first.digest(Path(__file__)) or lock["tasks"] != NEW:
                raise ValueError("The study changed")
            repair_trial.run(raw, evidence, out, workers, lock["decisions"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("step", choices=["fetch","first","lock","grade"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--grade-lock")
    transfer(**vars(parser.parse_args()))
