"""Metrik dan grafik evaluasi."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (RocCurveDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)

from src import config


def compute_metrics(y_true, proba):
    pred = proba >= 0.5
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred)),
        "recall": float(recall_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
        "classification_report": classification_report(
            y_true, pred, target_names=["Low Risk", "High Risk"], digits=4),
    }


def _save(name):
    plt.tight_layout()
    plt.savefig(config.PLOTS_DIR / name, dpi=130)
    plt.close()


def make_plots(y_test, probas, results, history):
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    plt.figure(figsize=(8, 4))
    for i, (name, m) in enumerate(results.items()):
        bars = plt.bar([x + i * 0.38 for x in range(len(keys))], [m["test"][k] for k in keys],
                       width=0.38, label=name)
        plt.bar_label(bars, fmt="%.3f", fontsize=8)
    plt.xticks([x + 0.19 for x in range(len(keys))], keys)
    plt.ylim(0, 1.12)
    plt.legend(ncols=2)
    plt.title("Perbandingan performa (data test)")
    _save("comparison.png")

    for name, m in results.items():
        plt.figure(figsize=(4.2, 3.6))
        sns.heatmap(m["test"]["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Low", "High"], yticklabels=["Low", "High"])
        plt.xlabel("Prediksi")
        plt.ylabel("Aktual")
        plt.title(name)
        _save(f"cm_{name.lower().replace(' ', '_')}.png")

    ax = plt.figure(figsize=(5, 4)).gca()
    for name, p in probas.items():
        RocCurveDisplay.from_predictions(y_test, p, name=name, ax=ax)
    _save("roc.png")

    plt.figure(figsize=(6, 3.5))
    plt.plot(history["loss"], label="train")
    plt.plot(history["val_loss"], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Learning curve MLP")
    _save("mlp_learning_curve.png")
