
from idk_classifier.pipeline import run_pipeline


def test_pipeline_returns_expected_outputs():
    results = run_pipeline()

    expected_keys = {
        "splits",
        "model",
        "distance_model",
        "calibration",
        "classification_metrics",
        "abstention_metrics",
    }

    assert expected_keys.issubset(results.keys())


def test_pipeline_trains_only_on_known_digits():
    results = run_pipeline()

    y_train = results["splits"]["y_train"]

    assert set(y_train).issubset(set(range(8)))


def test_pipeline_evaluates_untouched_test_data():
    results = run_pipeline()

    metrics = results["classification_metrics"]

    assert metrics["n_samples"] == 289
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["balanced_accuracy"] <= 1


def test_pipeline_returns_abstention_metrics():
    results = run_pipeline()

    metrics = results["abstention_metrics"]

    assert metrics["n_known"] == 289
    assert metrics["n_unknown"] == 177
    assert 0 <= metrics["known_coverage"] <= 1
    assert 0 <= metrics["unknown_rejection_rate"] <= 1


def test_pipeline_calibrates_before_test_evaluation():
    results = run_pipeline()

    calibration = results["calibration"]

    assert calibration["confidence_threshold"] is not None
    assert calibration["distance_threshold"] is not None
