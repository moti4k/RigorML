"""Translate retrieved mechanisms into bounded, fold-local challenger pipelines for B."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .recipes import Recipe, numeric_columns


@dataclass(frozen=True)
class Transfer:
    recipe: Recipe
    query: str
    caution: str


TEXT = Transfer(
    Recipe("lab_logratio", "logistic", "binary", "none",
           "Fit one-vs-rest log-count ratios inside the fold before regularized classification.",
           "text_word", ("nb-log-ratios-for-text", "naive-bayes-logcount-ratios", "nbsvm")),
    "Sparse documents supervised class imbalance binary word bigrams class conditional log count ratios",
    "Rare terms can memorize authors. Compare on new sources with the same binary vocabulary and no reweighting.")
CLASS = Transfer(
    Recipe("lab_likelihood", "gaussian", "numeric", "none",
           "Contrast independent Gaussian feature likelihoods per class with variance smoothing.",
           "linear_onehot", ("label-conditional-row-likelihood",)),
    "Different class conditional distributions of tabular fields row likelihood contrast",
    "This adapts the class conditional idea to continuous fields. Correlated inputs can overstate confidence.")
SMOOTH = Transfer(
    Recipe("lab_kernel_ridge", "ridge", "numeric", "none",
           "Ridge regression on radial similarities can share signal across nearby numeric observations.",
           "linear_onehot", ("rbf-kernel-ridge",)),
    "Smooth nonlinear regression with radial basis kernels on standardized numerical descriptors",
    "Distances may concentrate and the predictor can revert to its mean outside the observed support.")


def eligible(task, x):
    if task.text:
        return TEXT if task.classification and len(x) <= 20000 else None
    if not 0 < len(numeric_columns(x)) == x.shape[1] or x.shape[1] > 512:
        return None
    if task.classification:
        return CLASS
    if len(x) <= 2048 and task.metric in {"rmse", "mae", "r2"}:
        return SMOOTH
    return None


def attach(packet, spec):
    """Expose a transfer only if retrieval produced an eligible supporting source."""
    hits = [h for h in packet["evidence"] if h["method"] in spec.recipe.evidence and not h.get("missing")
            and h.get("source") and h.get("decision") is None]
    if not hits:
        return False
    packet["options"][spec.recipe.name] = spec.recipe.hypothesis
    packet["translation"] = dict(recipe=spec.recipe.name, source_id=hits[0]["id"], caution=spec.caution)
    return True


class LogRatio(TransformerMixin, BaseEstimator):
    """Supervised binary document representation. Fit after the fold vocabulary is fixed."""
    def fit(self, x, y):
        pos = np.asarray(y) == 1
        if not (pos.any() and (~pos).any()):
            raise ValueError("Both classes are needed for a log-count ratio")
        def log_rate(mask):
            counts = 1. + np.asarray(x[mask].sum(axis=0)).ravel()
            return np.log(counts/counts.sum())
        self.weights_ = log_rate(pos) - log_rate(~pos)
        return self

    def transform(self, x):
        return csr_matrix(x).multiply(self.weights_).tocsr()


def construct(task, recipe, x, seed):
    spec = eligible(task, x)
    if not spec or recipe != spec.recipe:
        raise ValueError("Unsupported transfer mechanism")
    if spec is TEXT:
        vocabulary = CountVectorizer(ngram_range=(1, 2), binary=True, max_features=40000,
                                     token_pattern=r"(?u)\b\w+\b")
        head = make_pipeline(LogRatio(), LogisticRegression(C=1., max_iter=500, random_state=seed))
        return make_pipeline(ColumnTransformer([("words", vocabulary, task.text)], sparse_threshold=1.),
                             OneVsRestClassifier(head, n_jobs=1))
    inputs = [SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()]
    if spec is CLASS:
        return make_pipeline(*inputs, GaussianNB(var_smoothing=.01))
    model = KernelRidge(alpha=.1, kernel="rbf", gamma=1./x.shape[1])
    return TransformedTargetRegressor(regressor=make_pipeline(*inputs, model), transformer=StandardScaler())
