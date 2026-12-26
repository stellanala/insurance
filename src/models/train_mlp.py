"""Tuning (validation split) dan training Feedforward Neural Network (Keras)."""
import json

import joblib
import keras
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from src import config
from src.data.preprocessing import build_preprocessor

CANDIDATES = [
    {"units": [64, 32], "dropout": 0.0, "lr": 1e-3},
    {"units": [64, 32], "dropout": 0.2, "lr": 1e-3},
    {"units": [128, 64, 32], "dropout": 0.2, "lr": 1e-3},
    {"units": [128, 64], "dropout": 0.1, "lr": 3e-3},
]
BATCH = 256


def build_model(n_features, units, dropout, lr):
    layers = [keras.layers.Input((n_features,))]
    for u in units:
        layers.append(keras.layers.Dense(u, activation="relu"))
        if dropout:
            layers.append(keras.layers.Dropout(dropout))
    layers.append(keras.layers.Dense(1, activation="sigmoid"))
    model = keras.Sequential(layers)
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model


def train_mlp(X_train, y_train):
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=config.VALID_SIZE, stratify=y_train,
        random_state=config.SEED)
    prep = build_preprocessor(X_fit, scale=True)
    A_fit, A_val = prep.fit_transform(X_fit), prep.transform(X_val)

    config.MLP_DIR.mkdir(parents=True, exist_ok=True)
    cache = config.MLP_DIR / "trials.json"  # agar tuning bisa dilanjutkan jika terhenti
    done = json.loads(cache.read_text()) if cache.exists() else []
    for params in CANDIDATES[len(done):]:
        keras.utils.set_random_seed(config.SEED)
        model = build_model(A_fit.shape[1], **params)
        stop = keras.callbacks.EarlyStopping("val_loss", patience=8, restore_best_weights=True)
        history = model.fit(A_fit, y_fit, validation_data=(A_val, y_val), epochs=80,
                            batch_size=BATCH, callbacks=[stop], verbose=0).history
        score = f1_score(y_val, model.predict(A_val, verbose=0).ravel() >= 0.5)
        epochs = int(np.argmin(history["val_loss"])) + 1
        trial = {**params, "epochs": epochs, "validation_f1": float(score)}
        print(trial, flush=True)
        done.append({"trial": trial, "history": history})
        cache.write_text(json.dumps(done))

    best = max(done, key=lambda d: d["trial"]["validation_f1"])
    history = best["history"]
    epochs, score = best["trial"]["epochs"], best["trial"]["validation_f1"]
    params = {k: best["trial"][k] for k in ("units", "dropout", "lr")}
    trials = [d["trial"] for d in done]
    # latih ulang pada seluruh data training agar setara dengan Random Forest
    keras.utils.set_random_seed(config.SEED)
    prep = build_preprocessor(X_train, scale=True)
    A_train = prep.fit_transform(X_train)
    model = build_model(A_train.shape[1], **params)
    model.fit(A_train, y_train, epochs=epochs, batch_size=BATCH, verbose=0)

    model.save(config.MLP_DIR / "model.keras")
    joblib.dump(prep, config.MLP_DIR / "preprocessor.joblib")
    info = {"best_params": {**params, "epochs": epochs}, "validation_f1": float(score),
            "trials": trials}
    return (prep, model), info, history
