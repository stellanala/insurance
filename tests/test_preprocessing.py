import numpy as np

from src import config
from src.data.preprocessing import build_preprocessor, load_data, split_data


def test_none_is_a_category():
    assert load_data().alcohol_freq.isna().sum() == 0


def test_split_has_no_leakage_columns_or_overlap():
    X_train, X_test, y_train, y_test = split_data(load_data())
    assert not set(config.EXCLUDED + [config.TARGET]) & set(X_train.columns)
    assert not set(X_train.index) & set(X_test.index)
    assert abs(y_train.mean() - y_test.mean()) < 0.001


def test_preprocessor_handles_missing_and_unknown():
    X = load_data().head(500)[["age", "bmi", "smoker"]]
    prep = build_preprocessor(X, scale=True).fit(X)
    row = X.head(1).copy()
    row["bmi"] = np.nan
    row["smoker"] = "Kategori Baru"
    assert np.isfinite(prep.transform(row)).all()
