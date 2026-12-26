"""Pemilihan fitur per kelompok input, hanya memakai data training."""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src import config
from src.data.preprocessing import build_preprocessor


def select_features(X_train, y_train):
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=config.VALID_SIZE, stratify=y_train,
        random_state=config.SEED)
    # model pemeringkat netral (bukan salah satu dari dua model yang dibandingkan)
    ranker = Pipeline([("prep", build_preprocessor(X_fit, scale=False)),
                       ("model", HistGradientBoostingClassifier(random_state=config.SEED))])
    ranker.fit(X_fit, y_fit)
    result = permutation_importance(ranker, X_val, y_val, scoring="f1", n_repeats=3,
                                    random_state=config.SEED)
    scores = pd.Series(result.importances_mean, index=X_train.columns)
    selected = []
    for quota, candidates in config.GROUPS.values():
        selected += list(scores[candidates].sort_values(ascending=False).index[:quota])
    return selected, scores.sort_values(ascending=False)
