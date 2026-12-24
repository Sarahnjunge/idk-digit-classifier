
import json

from idk_classifier.experiment import run_experiment


def test_run_experiment_saves_artifacts_and_report(tmp_path):
    artifact_dir = tmp_path / "artifacts"
    report_dir = tmp_path / "reports"

    results = run_experiment(
        random_state=42,
        artifact_dir=artifact_dir,
        report_dir=report_dir,
    )

    assert results["artifact_path"].exists()
    assert results["report_path"].exists()

    assert results["artifact_path"].name == "model.joblib"
    assert results["report_path"].name == "evaluation.json"

    with results["report_path"].open(encoding="utf-8") as file:
        report = json.load(file)

    assert report["metadata"]["random_state"] == 42
    assert report["metadata"]["data_splits"]["training_samples"] == 865
    assert "classification" in report
    assert "abstention" in report
