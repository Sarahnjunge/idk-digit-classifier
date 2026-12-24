
import json

from idk_classifier.pipeline import run_pipeline
from idk_classifier.reporting import save_evaluation_report


def test_save_evaluation_report(tmp_path):
    results = run_pipeline()

    report_path = save_evaluation_report(
        results,
        random_state=42,
        output_dir=tmp_path,
    )

    assert report_path.exists()

    with report_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    assert report["metadata"]["random_state"] == 42
    assert "classification" in report
    assert "abstention" in report
    assert "calibration" in report
    assert "python_version" in report["metadata"]
    assert "scikit_learn_version" in report["metadata"]
    assert "numpy_version" in report["metadata"]
    assert "joblib_version" in report["metadata"]
    assert report["metadata"]["data_splits"]["training_samples"] == 865
    assert report["metadata"]["data_splits"]["calibration_samples"] == 466
    assert report["metadata"]["data_splits"]["test_samples"] == 466


def test_report_contains_expected_metrics(tmp_path):
    results = run_pipeline()

    report_path = save_evaluation_report(
        results,
        output_dir=tmp_path,
    )

    with report_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    assert "accuracy" in report["classification"]
    assert "balanced_accuracy" in report["classification"]
    assert "known_coverage" in report["abstention"]
    assert "selective_accuracy" in report["abstention"]
    assert "unknown_rejection_rate" in report["abstention"]


def test_confusion_matrix_is_json_serializable(tmp_path):
    results = run_pipeline()

    report_path = save_evaluation_report(
        results,
        output_dir=tmp_path,
    )

    with report_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    confusion_matrix = report["classification"]["confusion_matrix"]

    assert isinstance(confusion_matrix, list)
    assert len(confusion_matrix) == 8
    assert len(confusion_matrix[0]) == 8
