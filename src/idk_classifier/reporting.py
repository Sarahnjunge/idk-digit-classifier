
"""Generate machine-readable experiment evaluation reports."""
from idk_classifier.metadata import collect_experiment_metadata
import json
from pathlib import Path

import numpy as np


def make_json_serializable(value):
    """Convert NumPy values into standard Python values."""

    if isinstance(value, dict):
        return {
            key: make_json_serializable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_json_serializable(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    return value


def save_evaluation_report(
    results,
    random_state=42,
    output_dir="reports",
):
    """Save experiment metrics as a JSON report."""

    report = {
    "metadata": collect_experiment_metadata(
        random_state=random_state,
        splits=results["splits"],
),
        "classification": results["classification_metrics"],
        "abstention": results["abstention_metrics"],
        "calibration": results["calibration"],
    }
    
    report = make_json_serializable(report)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    report_path = output_path / "evaluation.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return report_path
