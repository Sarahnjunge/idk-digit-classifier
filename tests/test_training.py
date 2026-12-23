import numpy as np
from sklearn.pipeline import Pipeline

from idk_classifier.data import load_dataset, split_known_unknown
from idk_classifier.training import build_pipeline, train_model


def test_build_pipeline():
    pipeline = build_pipeline()

    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ["scale", "model"]


def test_train_model():
    X, y = load_dataset()

    X_known, y_known, _, _ = split_known_unknown(X, y)

    model = train_model(X_known, y_known)

    predictions = model.predict(X_known[:10])

    assert predictions.shape == (10,)
    assert set(predictions).issubset(set(range(8)))


def test_predict_probabilities():
    X, y = load_dataset()

    X_known, y_known, _, _ = split_known_unknown(X, y)

    model = train_model(X_known, y_known)

    probabilities = model.predict_proba(X_known[:10])

    assert probabilities.shape == (10, 8)
    assert np.isfinite(probabilities).all()