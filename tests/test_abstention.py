import numpy as np
import pytest

from idk_classifier.abstention import evaluate_abstention


def test_evaluate_abstention_metrics():
    y_true = np.array([0, 1, 2, 8, 9])
    predictions = np.array([0, 1, 2, 8, 9])
    confidence = np.array([0.99, 0.80, 0.99, 0.99, 0.80])
    distances = np.array([2.0, 3.0, 2.0, 3.0, 6.0])

    results = evaluate_abstention(
        y_true, predictions, confidence, distances
    )

    assert results["known_coverage"] == pytest.approx(2 / 3)
    assert results["selective_accuracy"] == pytest.approx(1.0)
    assert results["unknown_acceptance_rate"] == pytest.approx(1 / 2)
    assert results["unknown_rejection_rate"] == pytest.approx(1 / 2)


def test_evaluate_abstention_counts():
    y_true = np.array([0, 1, 8, 9])
    predictions = np.array([0, 1, 8, 9])
    confidence = np.array([0.99, 0.80, 0.99, 0.80])
    distances = np.array([2.0, 2.0, 3.0, 3.0])

    results = evaluate_abstention(
        y_true, predictions, confidence, distances
    )

    assert results["n_samples"] == 4
    assert results["n_known"] == 2
    assert results["n_unknown"] == 2
    assert results["n_accepted_known"] == 1
    assert results["n_accepted_unknown"] == 1
    assert results["n_rejected"] == 2


def test_reject_empty_evaluation_data():
    with pytest.raises(ValueError, match="cannot be empty"):
        evaluate_abstention([], [], [], [])


def test_reject_data_without_known_samples():
    with pytest.raises(ValueError, match="known samples"):
        evaluate_abstention(
            [8, 9], [8, 9], [0.99, 0.99], [2.0, 2.0]
        )


def test_reject_data_without_unknown_samples():
    with pytest.raises(ValueError, match="unknown samples"):
        evaluate_abstention(
            [0, 1], [0, 1], [0.99, 0.99], [2.0, 2.0]
        )