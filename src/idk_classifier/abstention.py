import numpy as np


def evaluate_abstention(
    y_true,
    predictions,
    confidence,
    distances,
    confidence_threshold=0.95,
    distance_threshold=5.0,
):
    """Evaluate a classifier with a confidence-and-distance abstention rule."""

    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)
    confidence = np.asarray(confidence)
    distances = np.asarray(distances)

    if not (
        len(y_true)
        == len(predictions)
        == len(confidence)
        == len(distances)
    ):
        raise ValueError("All input arrays must have the same length.")

    if len(y_true) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    accepted = (
        (confidence >= confidence_threshold)
        & (distances <= distance_threshold)
    )

    known = y_true < 8
    unknown = ~known
    correct = predictions == y_true

    if not known.any():
        raise ValueError("Evaluation data must contain known samples.")

    if not unknown.any():
        raise ValueError("Evaluation data must contain unknown samples.")

    accepted_known = accepted & known
    accepted_unknown = accepted & unknown

    known_coverage = accepted_known.sum() / known.sum()
    known_rejection_rate = 1 - known_coverage

    unknown_acceptance_rate = (
        accepted_unknown.sum() / unknown.sum()
    )
    unknown_rejection_rate = 1 - unknown_acceptance_rate

    if accepted_known.any():
        selective_accuracy = correct[accepted_known].mean()
    else:
        selective_accuracy = 0.0

    return {
        "confidence_threshold": confidence_threshold,
        "distance_threshold": distance_threshold,
        "known_coverage": known_coverage,
        "known_rejection_rate": known_rejection_rate,
        "selective_accuracy": selective_accuracy,
        "unknown_acceptance_rate": unknown_acceptance_rate,
        "unknown_rejection_rate": unknown_rejection_rate,
        "n_samples": len(y_true),
        "n_known": known.sum(),
        "n_unknown": unknown.sum(),
        "n_accepted_known": accepted_known.sum(),
        "n_accepted_unknown": accepted_unknown.sum(),
        "n_rejected": (~accepted).sum(),
    }