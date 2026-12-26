"""Tuning (3-fold CV pada data training) dan training Random Forest."""
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src import config
from src.data.preprocessing import build_preprocessor

PARAM_GRID = {
    "model__max_depth": [12, 18],
    "model__min_samples_leaf": [3, 10],
    "model__max_features": ["sqrt", 0.5],
}


def train_random_forest(X_train, y_train):
    pipe = Pipeline([
        ("prep", build_preprocessor(X_train, scale=False)),
        ("model", RandomForestClassifier(n_estimators=150, random_state=config.SEED)),
    ])
    cv = StratifiedKFold(3, shuffle=True, random_state=config.SEED)
    search = GridSearchCV(pipe, PARAM_GRID, scoring="f1", cv=cv, verbose=1)
    search.fit(X_train, y_train)
    config.RF_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, config.RF_DIR / "pipeline.joblib", compress=3)
    info = {"best_params": search.best_params_, "validation_f1": float(search.best_score_)}
    return search.best_estimator_, info
