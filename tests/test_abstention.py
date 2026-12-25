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

@pytest.mark.parametrize(
    "argument",
    ["y_true", "predictions", "confidence", "distances"],
)
def test_reject_multidimensional_inputs(argument):
    inputs = {
        "y_true": [0, 1, 8, 9],
        "predictions": [0, 1, 8, 9],
        "confidence": [0.99, 0.80, 0.99, 0.80],
        "distances": [2.0, 2.0, 3.0, 3.0],
    }

    inputs[argument] = np.array(inputs[argument]).reshape(-1, 1)

    with pytest.raises(ValueError, match="one-dimensional"):
        evaluate_abstention(**inputs)

@pytest.mark.parametrize(
    "argument",
    ["y_true", "predictions", "confidence", "distances"],
)
def test_reject_non_numeric_inputs(argument):
    inputs = {
        "y_true": [0, 1, 8, 9],
        "predictions": [0, 1, 8, 9],
        "confidence": [0.99, 0.80, 0.99, 0.80],
        "distances": [2.0, 2.0, 3.0, 3.0],
    }

    inputs[argument] = ["invalid"] * 4

    with pytest.raises(ValueError, match="real numeric"):
        evaluate_abstention(**inputs)


@pytest.mark.parametrize(
    "argument",
    ["y_true", "predictions", "confidence", "distances"],
)
def test_reject_non_finite_inputs(argument):
    inputs = {
        "y_true": [0, 1, 8, 9],
        "predictions": [0, 1, 8, 9],
        "confidence": [0.99, 0.80, 0.99, 0.80],
        "distances": [2.0, 2.0, 3.0, 3.0],
    }

    inputs[argument] = [0, 1, np.nan, 9]

    with pytest.raises(ValueError, match="non-finite"):
        evaluate_abstention(**inputs)

@pytest.mark.parametrize("invalid_confidence", [-0.1, 1.1])
def test_reject_confidence_outside_valid_range(invalid_confidence):
    with pytest.raises(ValueError, match="between 0 and 1"):
        evaluate_abstention(
            y_true=[0, 1, 8, 9],
            predictions=[0, 1, 8, 9],
            confidence=[0.99, invalid_confidence, 0.99, 0.80],
            distances=[2.0, 2.0, 3.0, 3.0],
        )


def test_reject_negative_distances():
    with pytest.raises(ValueError, match="negative"):
        evaluate_abstention(
            y_true=[0, 1, 8, 9],
            predictions=[0, 1, 8, 9],
            confidence=[0.99, 0.80, 0.99, 0.80],
            distances=[2.0, -1.0, 3.0, 3.0],
        )


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1],
)
def test_reject_confidence_threshold_outside_valid_range(threshold):
    with pytest.raises(ValueError, match="between 0 and 1"):
        evaluate_abstention(
            y_true=[0, 1, 8, 9],
            predictions=[0, 1, 8, 9],
            confidence=[0.99, 0.80, 0.99, 0.80],
            distances=[2.0, 2.0, 3.0, 3.0],
            confidence_threshold=threshold,
        )


def test_reject_negative_distance_threshold():
    with pytest.raises(ValueError, match="cannot be negative"):
        evaluate_abstention(
            y_true=[0, 1, 8, 9],
            predictions=[0, 1, 8, 9],
            confidence=[0.99, 0.80, 0.99, 0.80],
            distances=[2.0, 2.0, 3.0, 3.0],
            distance_threshold=-1.0,
        )


@pytest.mark.parametrize(
    "threshold",
    [np.nan, np.inf, -np.inf, "invalid", True],
)
def test_reject_invalid_confidence_threshold_types(threshold):
    with pytest.raises(ValueError, match="finite number"):
        evaluate_abstention(
            y_true=[0, 1, 8, 9],
            predictions=[0, 1, 8, 9],
            confidence=[0.99, 0.80, 0.99, 0.80],
            distances=[2.0, 2.0, 3.0, 3.0],
            confidence_threshold=threshold,
        )

@pytest.mark.parametrize(
    "threshold",
    [np.nan, np.inf, -np.inf, "invalid", True],
)
def test_reject_invalid_distance_threshold_types(threshold):
    with pytest.raises(ValueError, match="finite number"):
        evaluate_abstention(
            y_true=[0, 1, 8, 9],
            predictions=[0, 1, 8, 9],
            confidence=[0.99, 0.80, 0.99, 0.80],
            distances=[2.0, 2.0, 3.0, 3.0],
            distance_threshold=threshold,
        )
@pytest.mark.parametrize("invalid_label", [-1, 10, 12])
def test_reject_invalid_true_digit_labels(invalid_label):
    with pytest.raises(ValueError, match="digit labels from 0 to 9"):
        evaluate_abstention(
            y_true=np.array([0, 8, invalid_label]),
            predictions=np.array([0, 8, 1]),
            confidence=np.array([0.9, 0.8, 0.7]),
            distances=np.array([1.0, 2.0, 3.0]),
        )


@pytest.mark.parametrize("invalid_label", [-1, 10, 12])
def test_reject_invalid_prediction_digit_labels(invalid_label):
    with pytest.raises(ValueError, match="digit labels from 0 to 9"):
        evaluate_abstention(
            y_true=np.array([0, 8, 1]),
            predictions=np.array([0, 8, invalid_label]),
            confidence=np.array([0.9, 0.8, 0.7]),
            distances=np.array([1.0, 2.0, 3.0]),
        )


def test_reject_non_integer_digit_labels():
    with pytest.raises(ValueError, match="integer digit labels"):
        evaluate_abstention(
            y_true=np.array([0.5, 8.0]),
            predictions=np.array([0, 8]),
            confidence=np.array([0.9, 0.8]),
            distances=np.array([1.0, 2.0]),
        )