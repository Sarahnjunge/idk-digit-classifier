
import numpy as np
import pytest

from idk_classifier.data import load_dataset
from idk_classifier.splitting import split_dataset
from idk_classifier.training import train_model
from idk_classifier.evaluation import evaluate_classifier


def test_evaluation_returns_expected_metrics():
    X, y = load_dataset()
    splits = split_dataset(X, y)

    model = train_model(
        splits["X_train"],
        splits["y_train"],
    )

    results = evaluate_classifier(
        model,
        splits["X_test"],
        splits["y_test"],
    )

    assert "accuracy" in results
    assert "balanced_accuracy" in results
    assert "confusion_matrix" in results
    assert "classification_report" in results
    assert "n_samples" in results


def test_evaluation_uses_only_known_samples():
    X, y = load_dataset()
    splits = split_dataset(X, y)

    model = train_model(
        splits["X_train"],
        splits["y_train"],
    )

    results = evaluate_classifier(
        model,
        splits["X_test"],
        splits["y_test"],
    )

    assert results["n_samples"] == 289


def test_confusion_matrix_has_expected_shape():
    X, y = load_dataset()
    splits = split_dataset(X, y)

    model = train_model(
        splits["X_train"],
        splits["y_train"],
    )

    results = evaluate_classifier(
        model,
        splits["X_test"],
        splits["y_test"],
    )

    assert results["confusion_matrix"].shape == (8, 8)


def test_evaluation_rejects_empty_known_samples():
    X = np.zeros((2, 64))
    y = np.array([8, 9])

    class DummyModel:
        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    with pytest.raises(ValueError, match="No known samples"):
        evaluate_classifier(DummyModel(), X, y)
