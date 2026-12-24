
import platform
import sklearn
import numpy
import joblib

from idk_classifier.metadata import collect_experiment_metadata


def test_collect_experiment_metadata():
    metadata = collect_experiment_metadata(random_state=42)

    assert metadata["python_version"] == platform.python_version()
    assert metadata["scikit_learn_version"] == sklearn.__version__
    assert metadata["numpy_version"] == numpy.__version__
    assert metadata["joblib_version"] == joblib.__version__


def test_metadata_contains_dataset_information():
    metadata = collect_experiment_metadata()

    dataset = metadata["dataset"]

    assert dataset["name"] == "scikit-learn digits"
    assert dataset["total_samples"] == 1797
    assert dataset["features_per_sample"] == 64
    assert dataset["known_classes"] == list(range(8))
    assert dataset["unknown_classes"] == [8, 9]


def test_metadata_records_random_state():
    metadata = collect_experiment_metadata(random_state=123)

    assert metadata["random_state"] == 123


def test_metadata_records_data_split_sizes():
    splits = {
        "y_train": [0] * 865,
        "y_calibration": [0] * 466,
        "y_test": [0] * 466,
    }

    metadata = collect_experiment_metadata(
        random_state=42,
        splits=splits,
    )

    assert metadata["data_splits"]["training_samples"] == 865
    assert metadata["data_splits"]["calibration_samples"] == 466
    assert metadata["data_splits"]["test_samples"] == 466
