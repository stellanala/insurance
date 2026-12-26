import pytest

from src.data.preprocessing import load_data
from src.models.predict import (MODEL_NAMES, load_features, load_model, predict_proba,
                                predict_batch, prepare_input)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_saved_model_predicts(name):
    X = prepare_input(load_data().head(20), load_features())
    proba = predict_proba(load_model(name), name, X)
    assert len(proba) == 20 and ((proba >= 0) & (proba <= 1)).all()


def test_missing_column_raises():
    with pytest.raises(ValueError):
        prepare_input(load_data().head(1)[["age"]], load_features())


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_batch_with_invalid_value(name):
    raw = load_data().head(5).astype({"age": object})
    raw.loc[0, "age"] = "abc"
    df, features = load_data(), load_features()
    numeric = list(df[features].select_dtypes("number").columns)
    out, invalid = predict_batch(load_model(name), name, raw, features, numeric)
    assert invalid and out.probability.between(0, 1).all()
