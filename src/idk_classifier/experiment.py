
"""Run and save a complete ML experiment."""

from idk_classifier.pipeline import run_pipeline
from idk_classifier.artifacts import save_artifacts
from idk_classifier.reporting import save_evaluation_report


def run_experiment(
    random_state=42,
    artifact_dir="artifacts",
    report_dir="reports",
):
    """Run the pipeline and save its model and evaluation report."""

    results = run_pipeline(random_state=random_state)

    artifact_path = save_artifacts(
        results["model"],
        results["distance_model"],
        results["calibration"],
        output_dir=artifact_dir,
    )

    report_path = save_evaluation_report(
        results,
        random_state=random_state,
        output_dir=report_dir,
    )

    results["artifact_path"] = artifact_path
    results["report_path"] = report_path

    return results
