
import numpy as np
import pytest

from idk_classifier.pipeline import run_pipeline
from idk_classifier.artifacts import save_artifacts, load_artifacts


def test_save_and_load_artifacts(tmp_path):
    results = run_pipeline()

    artifact_path = save_artifacts(
        results["model"],
        results["distance_model"],
        results["calibration"],
        output_dir=tmp_path,
    )

    assert artifact_path.exists()

    loaded = load_artifacts(artifact_path)

    assert "model" in loaded
    assert "distance_model" in loaded
    assert "confidence_threshold" in loaded
    assert "distance_threshold" in loaded


def test_loaded_model_produces_same_predictions(tmp_path):
    results = run_pipeline()

    artifact_path = save_artifacts(
        results["model"],
        results["distance_model"],
        results["calibration"],
        output_dir=tmp_path,
    )

    loaded = load_artifacts(artifact_path)

    X_test = results["splits"]["X_test"]

    original_predictions = results["model"].predict(X_test)
    loaded_predictions = loaded["model"].predict(X_test)

    np.testing.assert_array_equal(
        original_predictions,
        loaded_predictions,
    )


def test_load_missing_artifact_raises_error(tmp_path):
    missing_path = tmp_path / "missing.joblib"

    with pytest.raises(FileNotFoundError):
        load_artifacts(missing_path)
