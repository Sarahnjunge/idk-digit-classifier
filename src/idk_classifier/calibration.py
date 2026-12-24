import numpy as np

from idk_classifier.distance import calculate_distances
from idk_classifier.abstention import evaluate_abstention


def calibrate_thresholds(
    model,
    distance_model,
    X_calibration,
    y_calibration,
):
    """Select abstention thresholds using calibration data only."""

    probabilities = model.predict_proba(X_calibration)

    confidence = probabilities.max(axis=1)
    predictions = model.predict(X_calibration)

    distances = calculate_distances(
        model,
        distance_model,
        X_calibration,
    )

    threshold_candidates = [
        (0.70, 4.5),
        (0.80, 4.5),
        (0.90, 4.5),
        (0.80, 5.0),
        (0.90, 5.0),
        (0.95, 5.0),
        (0.90, 5.5),
    ]

    best_result = None

    for confidence_threshold, distance_threshold in threshold_candidates:

        results = evaluate_abstention(
            y_calibration,
            predictions,
            confidence,
            distances,
            confidence_threshold=confidence_threshold,
            distance_threshold=distance_threshold,
        )

        if results["selective_accuracy"] < 1.0:
            continue

        if results["unknown_acceptance_rate"] > 0.10:
            continue

        if best_result is None:
            best_result = results
            continue

        if results["known_coverage"] > best_result["known_coverage"]:
            best_result = results

    if best_result is None:
        raise ValueError("No acceptable threshold combination found.")

    return {
        "confidence_threshold": best_result["confidence_threshold"],
        "distance_threshold": best_result["distance_threshold"],
        "calibration_metrics": best_result,
    }