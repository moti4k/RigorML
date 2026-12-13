"""Static, location-preserving analysis of the C84 selection. No notebook execution."""
import argparse
import ast
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import warnings

from ml_system.campaign import code_flow, effects, research_index, techniques
from ml_system.campaign.ranked_sources import read_posts, normal_text


HERE = Path(__file__).parent
EXTRA = {
    "eda": {
        "describe": "summary", "duplicated": "duplicates", "value_counts": "frequencies",
        "nunique": "cardinality", "hist": "histogram", "boxplot": "box-plot",
        "pairplot": "pairs", "corr": "correlation", "isnull": "missingness",
        "isna": "missingness", "scatterplot": "scatter", "acf": "autocorrelation",
        "qqplot": "quantiles", "heatmap": "heatmap",
    },
    "preprocessing": {
        "MinMaxScaler": "min-max-scaling", "PowerTransformer": "power-transform",
        "KNNImputer": "neighbor-imputation", "IterativeImputer": "iterative-imputation",
        "PCA": "principal-components", "TruncatedSVD": "truncated-svd",
        "LabelEncoder": "label-encoding", "SMOTE": "smote", "log1p": "log1p",
    },
    "features": {
        "PolynomialFeatures": "polynomial-interactions", "HashingVectorizer": "text-hashing",
        "cut": "fixed-bins", "qcut": "quantile-bins", "get_group": "group-selection",
        "permutation_importance": "permutation-importance", "SelectKBest": "univariate-selection",
        "MelSpectrogram": "mel-spectrogram", "mfcc": "mfcc", "fft": "fourier",
    },
    "architecture": {
        "Embedding": "embedding-lookup", "Conv2D": "spatial-convolution", "Conv2d": "spatial-convolution",
        "Conv1D": "temporal-convolution", "BatchNorm2d": "batch-normalization",
        "Dropout": "dropout", "LayerNorm": "layer-normalization", "Attention": "attention",
        "MultiHeadAttention": "multihead-attention", "ResNet50": "resnet-50",
        "Bidirectional": "bidirectional-recurrence", "GlobalAveragePooling2D": "global-average-pool",
    },
    "model": {
        "ElasticNet": "elastic-net", "Lasso": "lasso", "SVC": "support-vector-classifier",
        "SVR": "support-vector-regressor", "KNeighborsClassifier": "nearest-neighbors",
        "KNeighborsRegressor": "nearest-neighbors", "HistGradientBoostingClassifier": "histogram-boosting",
        "HistGradientBoostingRegressor": "histogram-boosting", "LinearRegression": "linear-regression",
        "MLPClassifier": "multilayer-perceptron", "SGDClassifier": "sgd-classifier",
        "MultinomialNB": "multinomial-naive-bayes", "KMeans": "k-means",
        "GradientBoostingClassifier": "gradient-boosting", "GradientBoostingRegressor": "gradient-boosting",
    },
    "validation": {
        "cross_val_predict": "cross-fitted-predictions", "cross_val_score": "cross-validated-scoring",
        "GroupShuffleSplit": "group-shuffle-split", "RepeatedStratifiedKFold": "repeated-stratified",
        "StratifiedShuffleSplit": "stratified-shuffle", "roc_auc_score": "roc-auc",
        "log_loss": "log-loss", "accuracy_score": "accuracy", "f1_score": "f1",
        "average_precision_score": "average-precision", "mean_squared_error": "squared-error",
    },
    "training": {
        "EarlyStopping": "early-stopping", "ReduceLROnPlateau": "reduce-on-plateau",
        "ModelCheckpoint": "checkpoint", "CosineAnnealingLR": "cosine-schedule", "Adam": "adam",
        "BCEWithLogitsLoss": "binary-cross-entropy", "SmoothL1Loss": "smooth-l1",
        "RandomHorizontalFlip": "horizontal-flip", "RandomResizedCrop": "random-crop",
    },
    "ensemble": {"BaggingClassifier": "bagging", "BaggingRegressor": "bagging"},
}
EXTRA_NAMES = {api: f"{stage}:{label}" for stage, group in EXTRA.items() for api, label in group.items()}
R_LANG = re.compile(r"(?m)^\s*(?:library\s*\(|require\s*\(|\w+\s*<-)")


# Only exact constructor imports may participate in dataflow. The larger call
# dictionary above remains useful for finding examples in unsupported code.
SKLEARN = {
    "preprocessing": ["MinMaxScaler", "PowerTransformer", "PolynomialFeatures", "LabelEncoder"],
    "impute": ["KNNImputer", "IterativeImputer"],
    "decomposition": ["PCA", "TruncatedSVD"],
    "feature_extraction.text": ["HashingVectorizer"],
    "feature_selection": ["SelectKBest"],
    "linear_model": ["ElasticNet", "Lasso", "LinearRegression", "SGDClassifier"],
    "svm": ["SVC", "SVR"],
    "neighbors": ["KNeighborsClassifier", "KNeighborsRegressor"],
    "ensemble": ["HistGradientBoostingClassifier", "HistGradientBoostingRegressor",
                 "GradientBoostingClassifier", "GradientBoostingRegressor"],
    "neural_network": ["MLPClassifier"],
    "naive_bayes": ["MultinomialNB"],
    "cluster": ["KMeans"],
}
CONSTRUCTORS = {f"sklearn.{module}.{name}": EXTRA_NAMES[name]
                for module, names in SKLEARN.items() for name in names}


class StudyTrace(code_flow.Trace):
    def call(self, node, env):
        api = self.api(node.func, env)
        if api in CONSTRUCTORS:
            return code_flow.Instance(self.site(CONSTRUCTORS[api], api, node))
        return super().call(node, env)


def analyze(raw):
    """Call names are leads. The stricter dataflow parser supplies the only edges."""
    ipynb = raw.lstrip().startswith(b"{")
    path = Path("source.ipynb" if ipynb else "source.py")
    if ipynb:
        data = json.loads(raw)
        lang = data.get("metadata", {}).get("kernelspec", {}).get("language", "")
        if lang and not lang.lower().startswith("python"):
            return {"status": "other-language"}
    else:
        text = raw.decode("utf-8-sig")
        if R_LANG.search(text) or text.lstrip().startswith("<"):
            return {"status": "other-language"}
    units = list(techniques.code_units(path, raw))
    calls = {}
    parsed = 0
    digest = sha256()
    for cell, code in units:
        if not code.strip():
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(code)
            shape = ast.dump(tree, include_attributes=False)
        except (SyntaxError, RecursionError, ValueError):
            digest.update(b"unparsed\0" + code.encode() + b"\0")
            continue
        digest.update(shape.encode() + b"\0")
        parsed += 1
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            spelling = techniques.call_name(node.func)
            name = spelling.split(".")[-1]
            method = EXTRA_NAMES.get(name)
            if name in techniques.CALLS:
                if name in techniques.UNCERTAIN_RECEIVER and not isinstance(node.func, ast.Attribute):
                    continue
                if name == "join" and ("path.join" in spelling or isinstance(node.func.value, ast.Constant)):
                    continue
                method = ":".join(techniques.CALLS[name])
            if not method:
                continue
            key = (method, cell or 0, node.lineno, node.col_offset, node.end_lineno, node.end_col_offset)
            calls.setdefault(key, "heuristic" if name in techniques.UNCERTAIN_RECEIVER or name.islower() else "call")
    if not parsed:
        return {"status": "no-python"}
    trace = StudyTrace()
    errors = code_flow.trace_source(path, raw, trace)
    edges = []
    for relation, up, down in trace.edges:
        refs = []
        for site in (up, down):
            key = (site.method, site.cell or 0, site.line, site.column, site.end_line, site.end_column)
            calls[key] = "trace"
            refs.append(key)
        edges.append([*refs, relation])
    ordered = sorted(calls, key=lambda x: (*x[1:], x[0]))
    ids = {site: i for i, site in enumerate(ordered)}
    return dict(status="analyzed", format=path.suffix[1:], code_sha256=digest.hexdigest(),
                parsed=parsed, units=len(units), trace_errors=errors,
                steps=[[*site[:3], calls[site], *site[3:]] for site in ordered],
                edges=[list(edge) for edge in sorted({(ids[u], ids[v], rel) for u, v, rel in edges if u != v})])


def row_for(pick, cache, failures):
    source = cache / f"{pick['version']}.gz"
    if not source.exists():
        return dict(**pick, status=failures.get(pick["version"], "pending"))
    with gzip.open(source, "rb") as stream:
        raw = stream.read(techniques.LIMIT + 1)
    if len(raw) > techniques.LIMIT:
        raise ValueError("Unexpected oversized input")
    try:
        fields = analyze(raw)
    except (ValueError, KeyError, TypeError, RecursionError, AttributeError, IndexError, OverflowError) as e:
        fields = dict(status="unsupported-" + type(e).__name__)
    return dict(**pick, sha256=sha256(raw).hexdigest(), **fields)


def build(meta, out):
    cache = meta / "public-code"
    log = cache / "status.jsonl"
    failures = dict(json.loads(line) for line in log.read_text().splitlines()) if log.exists() else {}
    picks = json.loads((meta / "selection.json").read_text())
    out.mkdir(exist_ok=True, parents=True)
    previous = meta / "published.json"
    baseline = meta / "c84-base.jsonl.gz"
    if previous.exists():
        published = json.loads(previous.read_bytes())
        later = {r["version"] for r in published if r.get("batch") == 2}
        failures.update({r["version"]: r["status"] for r in published if "sha256" not in r})
    elif baseline.exists():
        with gzip.open(baseline) as stream:
            later = {r["version"] for r in map(json.loads, stream) if r["status"] == "pending"}
    else:
        later = set()
    records, seen = [], {}
    for pick in sorted(picks, key=lambda p: p["version"] in later):
        saved = cache / f"{pick['version']}.sklearn.json"
        raw = cache / f"{pick['version']}.gz"
        fields = json.loads(saved.read_text()) if raw.exists() and saved.exists() else {}
        if fields and fields["sha256"] == sha256(gzip.decompress(raw.read_bytes())).hexdigest():
            row = {**fields, **pick}
        else:
            row = row_for(pick, cache, failures)
            if "sha256" in row:
                saved.write_text(json.dumps(row))
        if pick["version"] in later and "sha256" in row:
            row["batch"] = 2
        if row.get("status") == "analyzed":
            first = seen.setdefault(row["code_sha256"], row["version"])
            if first != row["version"]:
                row = {k: v for k, v in row.items() if k not in ("steps", "edges")}
                row.update(status="duplicate", same_as=first)
        records.append(row)
    data = b"".join((json.dumps(x, sort_keys=True, separators=(",", ":")) + "\n").encode() for x in records)
    dest = out / "notebooks-c84.jsonl.gz"
    dest.write_bytes(gzip.compress(data, mtime=0))
    print(len(records), Counter(x["status"] for x in records), sha256(dest.read_bytes()).hexdigest())


def openers(meta):
    """Check original C51 bytes, opener identity, raw and rendered text hashes."""
    manifest = json.loads((HERE / "meta-kaggle-writeups-c51.json").read_bytes())
    with research_index.materialize(research_index.DEFAULT) as path, research_index.connect(path) as db:
        db.row_factory = sqlite3.Row
        records = {r["first_post"]: dict(r) for r in db.execute(
            "select * from primary_writeup where topic_status='primary_text_available'")}
    csv.field_size_limit(32 << 20)
    posts = {}
    for post, body, kind in read_posts(manifest, meta, {k: v["topic"] for k, v in records.items()}):
        r = records[post]
        text = normal_text(body, kind)
        if (sha256(body.encode()).hexdigest() != r["body_sha256"] or
                sha256(text.encode()).hexdigest() != json.loads(r["draft"])["text_sha256"]):
            raise ValueError(f"Changed post {post}")
        posts[r["topic"]] = dict(contest=r["contest"], rank=r["rank"], url=r["url"], text=text)
    if len(posts) != len(records):
        raise ValueError("Incomplete opener coverage")
    for item in effects.checked_effects():
        post = posts[int(item["url"].rsplit("/", 1)[1])]
        start, end = item["lines"]
        span = "\n".join(post["text"].splitlines()[start - 1:end])
        if (any(post[field] != item[field] for field in ("rank", "contest", "url"))
                or sha256(span.encode()).hexdigest() != item["span_sha256"]):
            raise ValueError(f"Stale comparison {item['url']}")
    (meta / "openers.json").write_text(json.dumps(posts))
    print(len(posts), "checked posts")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("meta", type=Path)
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--openers", action="store_true")
    args = ap.parse_args()
    if args.openers:
        openers(args.meta)
    else:
        build(args.meta, args.out)
