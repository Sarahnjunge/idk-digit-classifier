
"""Save and load trained model artifacts."""

from pathlib import Path

import joblib


def save_artifacts(
    model,
    distance_model,
    calibration,
    output_dir="artifacts",
):
    """Save the trained model and calibrated thresholds."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": model,
        "distance_model": distance_model,
        "confidence_threshold": calibration["confidence_threshold"],
        "distance_threshold": calibration["distance_threshold"],
    }

    artifact_path = output_path / "model.joblib"

    joblib.dump(artifact, artifact_path)

    return artifact_path


def load_artifacts(artifact_path="artifacts/model.joblib"):
    """Load a previously saved model artifact."""

    artifact_path = Path(artifact_path)

    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Artifact file not found: {artifact_path}"
        )

    return joblib.load(artifact_path)
