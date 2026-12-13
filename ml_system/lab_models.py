"""Extra mechanisms opt in only inside Lab. Every learned map lives in the fold."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.svm import SVC, SVR

from .recipes import Recipe, build, BANK, categorical_columns, numeric_columns


def extras(task, x, *, include_transfer=True):
    if include_transfer:
        from .lab_transfer import eligible
        spec = eligible(task, x)
        if spec:
            yield spec.recipe
    if task.text:
        yield Recipe("lab_boundary", "linear", "char_wb", "none",
                     "Boundary-aware substrings keep affixes without crossing tokens.",
                     "text_word", ("text-char",))
        return
    if not numeric_columns(x) or task.metric in {"log_rmse", "rmsle"}:
        return
    yield Recipe("lab_local", "rbf", "onehot", "none",
                 "Smooth local neighborhoods capture interactions missed by axis-aligned partitions.",
                 "linear_onehot", ("local-similarity",))
    if len(numeric_columns(x)) <= 80:
        yield Recipe("lab_shape", "spline", "onehot", "none",
                     "Nonlinear marginal effects plus a linear path permit extrapolation without tree interactions.",
                     "linear_onehot", ("additive-splines",))


def construct(task, recipe, x, seed):
    if recipe.name in {"lab_logratio", "lab_likelihood", "lab_kernel_ridge"}:
        from .lab_transfer import construct as transfer
        return transfer(task, recipe, x, seed)
    head = (LogisticRegression(C=3, max_iter=800, random_state=seed)
            if task.classification else Ridge(alpha=2, solver="lsqr"))
    if recipe.name == "lab_boundary":
        text = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=40000, sublinear_tf=True)
        return make_pipeline(ColumnTransformer([("substring", text, task.text)], sparse_threshold=1.), head)
    base = build(task, BANK[0], seed)[:-1]
    if recipe.name == "lab_shape":
        curves = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                               SplineTransformer(n_knots=5, degree=2, include_bias=False))
        return make_pipeline(make_union(base, ColumnTransformer([("curve", curves, numeric_columns(x))])), head)
    if recipe.name != "lab_local":
        raise ValueError("Unknown lab mechanism")
    if len(x) <= 3500:
        kernel = SVC(C=4, probability=True, random_state=seed) if task.classification else SVR(C=10)
        return make_pipeline(base, kernel)
    width = max(1, len(numeric_columns(x)) + len(categorical_columns(x)))
    return make_pipeline(base, Nystroem(gamma=1 / width, n_components=192, random_state=seed),
                         StandardScaler(), head)
