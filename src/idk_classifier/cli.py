
"""Command-line interface for running ML experiments."""

import argparse

from idk_classifier.experiment import run_experiment


def main():
    parser = argparse.ArgumentParser(
        description="Run the handwritten digit classification experiment."
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible data splitting.",
    )

    parser.add_argument(
        "--artifact-dir",
        default="artifacts",
        help="Directory for saved model artifacts.",
    )

    parser.add_argument(
        "--report-dir",
        default="reports",
        help="Directory for evaluation reports.",
    )

    args = parser.parse_args()

    results = run_experiment(
        random_state=args.random_state,
        artifact_dir=args.artifact_dir,
        report_dir=args.report_dir,
    )

    print("\nEXPERIMENT COMPLETE")
    print("-------------------")
    print(f"Classification accuracy: {results['classification_metrics']['accuracy']:.2%}")
    print(f"Balanced accuracy: {results['classification_metrics']['balanced_accuracy']:.2%}")
    print(f"Known coverage: {results['abstention_metrics']['known_coverage']:.2%}")
    print(f"Selective accuracy: {results['abstention_metrics']['selective_accuracy']:.2%}")
    print(f"Unknown acceptance: {results['abstention_metrics']['unknown_acceptance_rate']:.2%}")
    print(f"\nModel saved to: {results['artifact_path']}")
    print(f"Report saved to: {results['report_path']}")


if __name__ == "__main__":
    main()
