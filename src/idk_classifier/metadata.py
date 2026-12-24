
"""Collect metadata about an ML experiment."""

import platform

import joblib
import numpy
import sklearn



def collect_experiment_metadata(random_state=42, splits=None):
    """Collect environment and dataset information."""

    metadata = {
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": numpy.__version__,
        "joblib_version": joblib.__version__,
        "random_state": random_state,
        "dataset": {
            "name": "scikit-learn digits",
            "total_samples": 1797,
            "features_per_sample": 64,
            "known_classes": list(range(8)),
            "unknown_classes": [8, 9],
        },
    }

    if splits is not None:
        metadata["data_splits"] = {
            "training_samples": len(splits["y_train"]),
            "calibration_samples": len(splits["y_calibration"]),
            "test_samples": len(splits["y_test"]),
        }

    return metadata
