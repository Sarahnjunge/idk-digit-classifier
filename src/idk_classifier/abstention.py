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

    arrays = {
        "y_true": y_true,
        "predictions": predictions,
        "confidence": confidence,
        "distances": distances,
    }

    # Validate input array structure, types, and values.
    for name, array in arrays.items():
        if array.ndim != 1:
            raise ValueError(f"{name} must be a one-dimensional array.")

        if not np.issubdtype(array.dtype, np.number) or not np.isrealobj(array):
            raise ValueError(f"{name} must contain real numeric values.")

        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains non-finite values.")

    # Validate confidence threshold.
    if (
        not isinstance(confidence_threshold, (int, float, np.number))
        or isinstance(confidence_threshold, (bool, np.bool_))
        or not np.isfinite(confidence_threshold)
    ):
        raise ValueError("Confidence threshold must be a finite number.")

    if not 0 <= confidence_threshold <= 1:
        raise ValueError("Confidence threshold must be between 0 and 1.")

    # Validate distance threshold.
    if (
        not isinstance(distance_threshold, (int, float, np.number))
        or isinstance(distance_threshold, (bool, np.bool_))
        or not np.isfinite(distance_threshold)
    ):
        raise ValueError("Distance threshold must be a finite number.")

    if distance_threshold < 0:
        raise ValueError("Distance threshold cannot be negative.")

    # Validate confidence and distance values.
    if np.any((confidence < 0) | (confidence > 1)):
        raise ValueError("Confidence values must be between 0 and 1.")

    if np.any(distances < 0):
        raise ValueError("Distances cannot be negative.")

    # Validate array lengths.
    if not (
        len(y_true)
        == len(predictions)
        == len(confidence)
        == len(distances)
    ):
        raise ValueError("All input arrays must have the same length.")

    # Reject empty evaluation data before checking label types.
    if len(y_true) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    # Validate digit labels.
    if not np.issubdtype(y_true.dtype, np.integer):
        raise ValueError("y_true must contain integer digit labels.")

    if not np.isin(y_true, np.arange(10)).all():
        raise ValueError("y_true must contain digit labels from 0 to 9.")

    if not np.issubdtype(predictions.dtype, np.integer):
        raise ValueError("predictions must contain integer digit labels.")

    if not np.isin(predictions, np.arange(10)).all():
        raise ValueError("predictions must contain digit labels from 0 to 9.")

    # Apply the abstention rule.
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

    # Calculate evaluation metrics.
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