"""Jalankan seluruh eksperimen: python -m src.train

Opsi --resume melanjutkan training yang terhenti (memakai hasil yang sudah tersimpan).
"""
import json
import sys

from sklearn.inspection import permutation_importance

from src import config
from src.data.feature_selection import select_features
from src.data.preprocessing import load_data, split_data
from src.models.evaluate import compute_metrics, make_plots
from src.models.predict import load_model, predict_proba
from src.models.train_mlp import train_mlp
from src.models.train_random_forest import train_random_forest


def main():
    X_train, X_test, y_train, y_test = split_data(load_data())
    features, scores = select_features(X_train, y_train)
    X_train, X_test = X_train[features], X_test[features]
    config.MODELS_DIR.mkdir(exist_ok=True)
    (config.MODELS_DIR / "features.json").write_text(json.dumps(features, indent=2))
    print("Fitur:", features, flush=True)

    info_path = config.RF_DIR / "info.json"
    if "--resume" in sys.argv and info_path.exists():
        rf, rf_info = load_model("Random Forest"), json.loads(info_path.read_text())
    else:
        rf, rf_info = train_random_forest(X_train, y_train)
        info_path.write_text(json.dumps(rf_info))
    print("RF:", rf_info, flush=True)
    if "--resume" not in sys.argv:
        (config.MLP_DIR / "trials.json").unlink(missing_ok=True)
    mlp, mlp_info, history = train_mlp(X_train, y_train)

    results, probas = {}, {}
    for name, model, info in [("Random Forest", rf, rf_info), ("MLP", mlp, mlp_info)]:
        probas[name] = predict_proba(model, name, X_test)
        results[name] = {
            **info,
            "train": compute_metrics(y_train, predict_proba(model, name, X_train)),
            "test": compute_metrics(y_test, probas[name]),
        }

    importance = permutation_importance(rf, X_test, y_test, scoring="f1", n_repeats=3,
                                        random_state=config.SEED).importances_mean
    best = max(results, key=lambda n: results[n]["validation_f1"])  # bukan dari data test
    wrong = {n: (p >= 0.5) != y_test.to_numpy() for n, p in probas.items()}
    report = {
        "n_train": len(X_train), "n_test": len(X_test), "features": features,
        "selection_scores": scores.round(5).to_dict(),
        "rf_permutation_importance": dict(zip(features, importance.round(5).tolist())),
        "best_model": best,
        "errors": {"rf_only": int((wrong["Random Forest"] & ~wrong["MLP"]).sum()),
                   "mlp_only": int((wrong["MLP"] & ~wrong["Random Forest"]).sum()),
                   "both": int((wrong["MLP"] & wrong["Random Forest"]).sum())},
        "models": results,
    }
    config.ARTIFACTS_DIR.mkdir(exist_ok=True)
    (config.ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    make_plots(y_test, probas, results, history)
    for name, r in results.items():
        for part in ("train", "test"):
            print(name, part, {k: round(v, 4) for k, v in r[part].items()
                               if isinstance(v, float)})
        print(r["test"]["confusion_matrix"])
        print(r["test"]["classification_report"])
    print("best:", best, report["errors"])
    print(report["rf_permutation_importance"])


if __name__ == "__main__":
    main()
