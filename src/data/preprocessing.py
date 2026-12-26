"""Pemuatan data, split, dan pipeline preprocessing (dipakai training dan inference)."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def load_data(path=config.DATA_PATH) -> pd.DataFrame:
    # "None" pada alcohol_freq adalah kategori sah, bukan missing value
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def split_data(df: pd.DataFrame):
    X = df.drop(columns=[config.TARGET, *config.EXCLUDED], errors="ignore")
    y = df[config.TARGET]
    return train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                            random_state=config.SEED)


def build_preprocessor(X: pd.DataFrame, scale: bool) -> ColumnTransformer:
    numeric = list(X.select_dtypes("number").columns)
    categorical = [c for c in X.columns if c not in numeric]
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer([("num", Pipeline(num_steps), numeric),
                              ("cat", Pipeline(cat_steps), categorical)])
