import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class SkillsMultiHot(BaseEstimator, TransformerMixin):
    """Turns 'Python, SQL' strings into multi-hot columns."""
    def fit(self, X, y=None):
        s = pd.Series(np.ravel(X)).str.split(",").explode().str.strip()
        self.vocab_ = sorted(s.unique()); return self
    def transform(self, X):
        sets = pd.Series(np.ravel(X)).apply(lambda v: {t.strip() for t in v.split(",")})
        return np.array([[int(t in st) for t in self.vocab_] for st in sets])
    def get_feature_names_out(self, _=None): return np.array([f"skill_{t}" for t in self.vocab_])
