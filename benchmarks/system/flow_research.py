import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.sparse import csr_matrix
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def fit(x, y, *, metric, seed):
    if metric != 'log_loss':
        raise ValueError('Expected log_loss')
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != len(x) or len(y) == 0:
        raise ValueError('Expected one target per training row')
    classes = np.unique(y)
    if len(classes) == 1:
        return DummyClassifier(strategy='prior').fit(x, y)
    if len(classes) != 2:
        raise ValueError('Expected a binary target')

    shares = ['buy_share_4', 'buy_share_16', 'buy_share_64',
              'buy_share_256', 'buy_share_300s', 'buy_share_3600s',
              'buy_share_86400s']
    activity = ['activity_300s', 'activity_3600s', 'activity_86400s',
                'total', 'frequency']

    def fn(func, **kwargs):
        return FunctionTransformer(func, kw_args=kwargs, validate=False)

    def block(name, columns, fill, *operations):
        transform = make_pipeline(
            fn(np.asarray, dtype=np.float64),
            fn(np.nan_to_num, nan=fill, posinf=fill, neginf=fill),
            *operations
        )
        return (name, transform, columns)

    # The first five outputs are scalar signals in a fixed order.
    # Differences are short horizon minus long horizon.
    features = ColumnTransformer([
        block('previous', ['previous'], 0.0),
        block('event_change', ['buy_share_256', 'buy_share_16'],
              0.5, fn(np.diff, axis=1)),
        block('clock_change', ['buy_share_86400s', 'buy_share_300s'],
              0.5, fn(np.diff, axis=1)),
        block('staleness', ['seconds_since'], 0.0, fn(np.arcsinh)),
        block('concentration', ['activity_3600s', 'activity_300s'],
              0.0, fn(np.arcsinh), fn(np.diff, axis=1)),
        block('shares', shares, 0.5, fn(np.clip, a_min=0.0, a_max=1.0)),
        block('share_odds', shares, 0.5,
              fn(np.clip, a_min=0.01, a_max=0.99), fn(logit)),
        block('activity', activity, 0.0, fn(np.arcsinh))
    ], remainder='drop', n_jobs=1, sparse_threshold=0.0)

    # Cross three directional signals with two reliability proxies.
    # Bounded products limit the influence of extreme activity values.
    pairs = [[i, j] for i in (0, 1, 2) for j in (3, 4)]
    interactions = make_pipeline(
        fn(np.take, indices=pairs, axis=1),
        fn(np.tanh),
        fn(np.prod, axis=2)
    )
    augmented = FeatureUnion([
        ('main', 'passthrough'),
        ('interactions', interactions)
    ], n_jobs=1)

    model = make_pipeline(
        features,
        StandardScaler(),
        fn(np.clip, a_min=-4.0, a_max=4.0),
        augmented,
        fn(csr_matrix),
        LogisticRegression(
            solver='liblinear', C=0.05, max_iter=1000,
            tol=1e-7, intercept_scaling=5.0,
            random_state=int(seed)
        )
    )
    return model.fit(x, y)
