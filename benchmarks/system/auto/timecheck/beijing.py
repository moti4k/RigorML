"""Write a separate prefix first. Generate the full input only after retaining the pilot receipt."""

import sys
import csv
from pathlib import Path
from datetime import datetime, timedelta
from io import TextIOWrapper
from zipfile import ZipFile

from ml_system.auto.seal import sha


def convert(path, output, full):
    if sha(path) != "40cdd29c24918e855133dce280ff59779bb0b5852898e05bafcf422a4cc0a175":
        raise ValueError("Archive digest mismatch")
    with (
        ZipFile(path) as archive,
        archive.open("PRSA_data_2010.1.1-2014.12.31.csv") as f,
        output.open("x", newline="") as out,
    ):
        values = csv.DictReader(TextIOWrapper(f, encoding="ascii"))
        write = csv.writer(out).writerow
        write(["tick", "PRES", "TEMP"])
        for t in range(43824 if full else 21912):
            row = next(values)
            stamp = datetime(*(int(row[k]) for k in ("year", "month", "day", "hour")))
            if stamp != datetime(2010, 1, 1) + timedelta(hours=t):
                raise ValueError("Unexpected clock")
            write([t, row["PRES"], row["TEMP"]])
        if full and next(values, None) is not None:
            raise ValueError("Unexpected extra rows")


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] == ["--full"])
