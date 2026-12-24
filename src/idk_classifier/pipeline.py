
"""End-to-end reproducible ML experiment pipeline."""

from idk_classifier.data import load_dataset, validate_dataset
from idk_classifier.splitting import split_dataset
from idk_classifier.training import train_model
from idk_classifier.distance import (
    fit_distance_model,
    calculate_distances,
)
from idk_classifier.calibration import calibrate_thresholds
from idk_classifier.evaluation import evaluate_classifier
from idk_classifier.abstention import evaluate_abstention


def run_pipeline(random_state=42):
    """Run the complete training, calibration and evaluation workflow."""

    # 1. Load and validate data
    X, y = load_dataset()
    validate_dataset(X, y)

    # 2. Split data
    splits = split_dataset(X, y, random_state=random_state)

    # 3. Train classifier using training data only
    model = train_model(
        splits["X_train"],
        splits["y_train"],
    )

    # 4. Fit distance model using training data only
    distance_model = fit_distance_model(
        model,
        splits["X_train"],
    )

    # 5. Select thresholds using calibration data only
    calibration = calibrate_thresholds(
        model,
        distance_model,
        splits["X_calibration"],
        splits["y_calibration"],
    )

    # 6. Evaluate on untouched test data
    X_test = splits["X_test"]
    y_test = splits["y_test"]

    classification_metrics = evaluate_classifier(
        model,
        X_test,
        y_test,
    )

    probabilities = model.predict_proba(X_test)
    predictions = model.predict(X_test)
    confidence = probabilities.max(axis=1)

    distances = calculate_distances(
        model,
        distance_model,
        X_test,
    )

    abstention_metrics = evaluate_abstention(
        y_test,
        predictions,
        confidence,
        distances,
        confidence_threshold=calibration["confidence_threshold"],
        distance_threshold=calibration["distance_threshold"],
    )

    # 7. Return experiment results
    return {
        "splits": splits,
        "model": model,
        "distance_model": distance_model,
        "calibration": calibration,
        "classification_metrics": classification_metrics,
        "abstention_metrics": abstention_metrics,
    }
