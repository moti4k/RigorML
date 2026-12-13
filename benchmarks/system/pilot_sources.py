"""Rebuild the twelve pilot tables outside the checkout. No models or scores."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite, prod
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

REGISTRY = Path(__file__).with_name("pilot-sources.json")
MAX_BYTES = 4_000_000


def save(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to replace different bytes at {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)


def fetch(spec, cache):
    url = spec["url"]
    path = cache / (spec["family"] + Path(url).suffix) if cache else None
    if path and path.is_file():
        raw = path.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES or sha256(raw).hexdigest() != spec["source_sha256"]:
        raise ValueError(f"Unexpected source bytes for {spec['family']}")
    if path:
        save(path, raw)
    return raw


def member(raw, name):
    with ZipFile(BytesIO(raw)) as archive:
        return archive.read(name)


def read(data, **kwargs):
    # Preserve decimal spellings across machines and avoid implicit NA tokens in text.
    return pd.read_csv(BytesIO(data), dtype=str, keep_default_na=False, na_values=["?", "NaN", ""], **kwargs)


def shuffled(frame, name):
    # Source order sometimes reveals a label. Fix the order independent of RNG versions.
    order = sorted(range(len(frame)), key=lambda i: sha256(f"{name}/{i}".encode()).digest())
    return frame.iloc[order]


def unique_text(frame):
    key = frame.iloc[:, 0].str.casefold().str.replace(r"[\W_]+", "", regex=True)
    return frame.loc[key.ne("") & ~key.duplicated(keep=False)]


def transform(name, raw):
    if name == "glyphs":
        data = read(member(raw, "semeion.data"), sep=r"\s+", header=None).astype(float)
        labels = data.iloc[:, 256:]
        if not data.isin([0, 1]).all().all() or not labels.sum(axis=1).eq(1).all():
            raise ValueError("Invalid binary pixels or digit indicators")
        frame = data.iloc[:, :256].astype(int)
        frame.columns = [f"pixel_{i:03d}" for i in range(256)]
        return frame.assign(digit=labels.idxmax(axis=1) - 256)

    if name == "rooms":
        columns = [f"signal_{i}" for i in range(1, 8)] + ["room"]
        return read(member(raw, "wifi_localization.txt"), sep="\t", names=columns)

    if name == "fruit":
        return read(raw).rename(columns={"Class": "variety"})

    if name == "printing":
        frame = read(raw).dropna(subset=["job number", "band type"])
        frame = frame.drop(columns=["timestamp", "cylinder number", "customer", "ink color",
                                    "cylinder division"])
        frame.columns = frame.columns.str.replace(" ", "_")
        for col in frame.loc[:, "grain_screened":"plating_tank"]:
            frame[col] = frame[col].str.lower()
        frame["caliper"] = pd.to_numeric(frame["caliper"])
        frame["job_number"] = frame["job_number"].factorize()[0]
        return frame.rename(columns={"job_number": "job", "band_type": "defect"})

    if name == "sounds":
        frame = read(member(raw, "Frogs_MFCCs.csv"))
        frame = frame[frame.Family.isin(["Hylidae", "Leptodactylidae"])]
        frame = shuffled(frame, "recording").groupby("RecordID").head(60)
        frame = frame.drop(columns=["Species", "Genus"])
        frame.columns = [f"mfcc_{i:02d}" for i in range(1, 23)] + ["family", "recording"]
        return frame

    if name == "requests":
        train = json.loads(member(raw, "clinc150_uci/data_full.json"))["train"]
        frame = pd.DataFrame(train, columns=["utterance", "intent"])
        intents = {"cook_time", "food_last", "ingredient_substitution", "ingredients_list",
                   "meal_suggestion", "measurement_conversion", "recipe", "calories",
                   "nutrition_info", "restaurant_suggestion"}
        return unique_text(frame[frame.intent.isin(intents)])

    if name == "abstracts":
        papers = json.loads(member(raw, "classified_abstracts.json"))
        frame = pd.DataFrame(papers, columns=["Abstract", "Label"])
        return unique_text(frame.rename(columns={"Abstract": "abstract", "Label": "uses_ml"}))

    if name == "motor":
        frame = read(member(raw, "synchronous machine.csv"), sep=";")
        # dIf is the target minus a constant. Power factor error is redundant.
        frame = frame[["Iy", "PF", "If"]].replace(",", ".", regex=True)
        frame.columns = ["load_current", "power_factor", "excitation_current"]
        return frame

    if name == "hulls":
        columns = ["buoyancy_position", "prismatic", "length_displacement", "beam_draught",
                   "length_beam", "froude", "resistance"]
        frame = read(member(raw, "yacht_hydrodynamics.data"), sep=r"\s+", names=columns)
        frame["hull"] = frame.groupby(columns[:5]).ngroup()
        return frame

    if name == "posts":
        columns = ["Page total likes", "Type", "Category", "Post Month", "Post Weekday",
                   "Post Hour", "Paid", "Lifetime Post Total Reach"]
        frame = read(raw)[columns]
        frame = frame[~frame.duplicated(columns[:-1], keep=False)]
        frame.columns = ["page_likes", "format", "category", "month", "weekday", "hour", "paid", "reach"]
        return frame

    if name == "effluent":
        # Plant inlet, primary and secondary settler inputs only. No output-derived ratios.
        frame = read(member(raw, "water-treatment.data"), header=None)[[*range(23), 26]]
        frame.columns = ["date", "in_flow", "in_zinc", "in_ph", "in_bod", "in_cod", "in_solids",
                         "in_volatile", "in_sediments", "in_conductivity", "primary_ph", "primary_bod",
                         "primary_solids", "primary_volatile", "primary_sediments", "primary_conductivity",
                         "secondary_ph", "secondary_bod", "secondary_cod", "secondary_solids",
                         "secondary_volatile", "secondary_sediments", "secondary_conductivity", "out_solids"]
        frame.date = pd.to_datetime(frame.date, format="D-%d/%m/%y").dt.strftime("%Y-%m-%d")
        return frame.dropna(subset=["out_solids"])

    if name == "temperature":
        frame = read(member(raw, "Bias_correction_ucl.csv"))
        # Skip undated summary rows. Leave two intervening dates for next-day outcomes.
        dates = sorted(frame.Date.dropna().unique())[::3]
        frame = frame[frame.Date.isin(dates) & frame.Next_Tmax.notna()]
        return frame.drop(columns=["station", "Solar radiation", "Next_Tmin"])

    raise ValueError(f"Unknown pilot task {name}")


def build(spec, raw):
    frame = transform(spec["name"], raw)
    if spec.get("time"):
        frame = frame.sort_values(spec["time"], kind="stable")
    else:
        frame = shuffled(frame, spec["name"])
    return frame.to_csv(index=False, lineterminator="\n").encode()


def validate(spec, data):
    if sha256(data).hexdigest() != spec["csv_sha256"]:
        raise ValueError(f"Unexpected transformed bytes for {spec['name']}")
    frame = pd.read_csv(BytesIO(data))
    group, time, target = spec.get("group"), spec.get("time"), spec["target"]
    keys = [k for k in (group, time) if k]
    if len(keys) > 1 or frame[[target, *keys]].isna().any().any():
        raise ValueError("Invalid split keys or missing labels")
    if len(frame) != spec["rows"] or not 1 <= len(frame) <= 3000:
        raise ValueError("Unexpected row count")
    if spec["task"] == "classification":
        counts = frame[target].value_counts()
        if len(counts) < 2 or counts.min() < 50:
            raise ValueError("Insufficient class support")
    elif spec["task"] != "regression" or not frame[target].map(isfinite).all():
        raise ValueError("Invalid regression labels or task")
    if time and not frame[time].is_monotonic_increasing:
        raise ValueError("Dates out of order")
    features = frame.drop(columns=[target, *keys])
    if spec.get("text") and list(features) != [spec["text"]]:
        raise ValueError("Expected one text input")
    if spec.get("image_shape") and features.shape[1] != prod(spec["image_shape"]):
        raise ValueError("Unexpected flattened image dimensions")
    if keys:
        hashes = pd.util.hash_pandas_object(features, index=False)
        if frame[keys[0]].groupby(hashes).nunique().gt(1).any():
            raise ValueError("Identical features span multiple split units")
    elif features.duplicated().any():
        raise ValueError("Duplicate independent examples")


def prepare(directory, cache=None):
    cases = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if len(cases) != 12 or any(len({s[k] for s in cases}) != 12 for k in ("name", "family", "url")):
        raise ValueError("Expected twelve distinct tasks and sources")
    manifest = []
    for spec in cases:
        data = build(spec, fetch(spec, cache))
        validate(spec, data)
        entry = {"group": None, "time": None, "text": None, **spec, "csv": spec["name"] + ".csv"}
        save(directory / entry["csv"], data)
        manifest.append(entry)
        print(entry["name"], entry["rows"], entry["csv_sha256"], flush=True)
    save(directory / "manifest.json", (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--cache", type=Path, help="Optional private directory for verified source files")
    args = cli.parse_args()
    prepare(args.directory, args.cache)
