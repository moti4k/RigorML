"""Prespecified conditional-sign control from the January and June replay."""
import numpy as np
from sklearn.linear_model import LogisticRegression


class SignLogit:
    @staticmethod
    def transform(x):
        p = x.frequency.to_numpy()
        return np.column_stack([np.log(p/(1-p)),x.previous,x.buy_share_4,x.buy_share_16])

    def fit(self,x,y):
        self.model = LogisticRegression(max_iter=500).fit(self.transform(x),y)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self,x):
        return self.model.predict_proba(self.transform(x))


def fit(x,y,*,metric,seed):
    return SignLogit().fit(x,y)
