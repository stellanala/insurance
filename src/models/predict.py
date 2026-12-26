"""Inference: preprocessing sama persis dengan training."""
import json

import joblib
import pandas as pd

from src import config

MODEL_NAMES = ("Random Forest", "MLP")


def load_features() -> list[str]:
    return json.loads((config.MODELS_DIR / "features.json").read_text())


def load_model(name: str):
    if name == "Random Forest":
        return joblib.load(config.RF_DIR / "pipeline.joblib")
    if name == "MLP":
        import keras
        return (joblib.load(config.MLP_DIR / "preprocessor.joblib"),
                keras.models.load_model(config.MLP_DIR / "model.keras"))
    raise ValueError(f"Model tidak dikenal: {name}")


def prepare_input(data: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    data = data.copy()
    # jika kolom penyakit lengkap, hitung chronic_count agar konsisten
    if set(config.DISEASES) <= set(data.columns):
        data["chronic_count"] = data[config.DISEASES].sum(axis=1, min_count=10)
    missing = [c for c in features if c not in data.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ada: {', '.join(missing)}")
    return data[features]


def predict_proba(model, name: str, X: pd.DataFrame):
    if name == "MLP":
        prep, net = model
        return net.predict(prep.transform(X), verbose=0).ravel()
    return model.predict_proba(X)[:, 1]


def predict_batch(model, name: str, raw: pd.DataFrame, features: list[str], numeric: list[str]):
    """Kembalikan (hasil, ada_nilai_tidak_valid)."""
    if raw.empty:
        raise ValueError("File tidak berisi data.")
    X = prepare_input(raw, features).copy()
    for col in numeric:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    proba = predict_proba(model, name, X)
    out = raw.assign(probability=proba, prediction=(proba >= 0.5).astype(int))
    return out, bool(X.isna().any().any())
