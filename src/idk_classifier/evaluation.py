
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)


def evaluate_classifier(model, X_test, y_test):
    """Evaluate classification performance on known test samples."""

    known_mask = y_test < 8

    X_known = X_test[known_mask]
    y_known = y_test[known_mask]

    if len(y_known) == 0:
        raise ValueError("No known samples available for evaluation.")

    predictions = model.predict(X_known)

    return {
        "accuracy": accuracy_score(y_known, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_known, predictions
        ),
        "confusion_matrix": confusion_matrix(
            y_known, predictions, labels=list(range(8))
        ),
        "classification_report": classification_report(
            y_known,
            predictions,
            labels=list(range(8)),
            output_dict=True,
            zero_division=0,
        ),
        "n_samples": len(y_known),
    }
