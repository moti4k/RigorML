"""Manually translated from sealed independent answers. Common seeds and single-thread cap."""
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def original(key, y, seed):
    balanced = dict(random_state=seed, class_weight="balanced")
    tree = dict(**balanced, n_jobs=1)
    scale = [StandardScaler()]
    return {
        "own01": ([Normalizer()], SVC(kernel="linear", C=10000, probability=True, random_state=seed)),
        "own02": ([], ExtraTreesClassifier(600, **tree)),
        "own03": ([], RandomForestClassifier(500, max_features=.8, min_samples_leaf=2, **tree)),
        "own04": (scale, LogisticRegression(C=.5, solver="liblinear", max_iter=1000, **balanced)),
        "own05": ([], HistGradientBoostingClassifier(max_iter=200, learning_rate=.06, max_leaf_nodes=15,
                                                      min_samples_leaf=10, l2_regularization=1,
                                                      early_stopping=False, **balanced)),
        "own06": (scale, SVC(C=3, probability=True, **balanced)),
        "own07": ([], ExtraTreesClassifier(500, **tree)),
        "own08": (scale, LogisticRegression(C=.05, solver="liblinear", max_iter=2000, **balanced)),
        "own09": ([], DecisionTreeClassifier(criterion="entropy", **balanced)),
        "own10": ([], RandomForestClassifier(600, max_features=2, min_samples_leaf=10, **tree)),
        "own11": ([], ExtraTreesClassifier(800, **tree)),
        "own12": (scale, SVC(C=10, probability=True, **balanced)),
        "own13": ([], RandomForestClassifier(600, criterion="entropy", max_features=.75, **tree)),
        "own14": ([], SVC(C=10, probability=True, random_state=seed)),
        "own15": (scale, LogisticRegression(C=.1, solver="liblinear", max_iter=3000, **balanced)),
        "own16": ([], ExtraTreesClassifier(800, min_samples_leaf=2, **tree)),
    }[key]
