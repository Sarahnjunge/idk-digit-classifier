
import numpy as np

from idk_classifier.data import load_dataset
from idk_classifier.splitting import split_dataset


def test_split_dataset_shapes():
    X, y = load_dataset()

    splits = split_dataset(X, y)

    assert splits["X_train"].shape[0] + \
        splits["X_calibration"].shape[0] + \
        splits["X_test"].shape[0] == len(X)


def test_training_contains_only_known_digits():
    X, y = load_dataset()

    splits = split_dataset(X, y)

    assert set(splits["y_train"]).issubset(set(range(8)))


def test_calibration_contains_known_and_unknown_digits():
    X, y = load_dataset()

    splits = split_dataset(X, y)

    assert set(splits["y_calibration"]) == set(range(10))


def test_test_contains_known_and_unknown_digits():
    X, y = load_dataset()

    splits = split_dataset(X, y)

    assert set(splits["y_test"]) == set(range(10))


def test_splitting_is_reproducible():
    X, y = load_dataset()

    first = split_dataset(X, y, random_state=42)
    second = split_dataset(X, y, random_state=42)

    np.testing.assert_array_equal(
        first["X_train"],
        second["X_train"],
    )

    np.testing.assert_array_equal(
        first["X_test"],
        second["X_test"],
    )


def test_training_and_test_data_are_separate():
    X, y = load_dataset()

    splits = split_dataset(X, y)

    training_samples = {
        row.tobytes() for row in splits["X_train"]
    }

    test_samples = {
        row.tobytes() for row in splits["X_test"]
    }

    assert training_samples.isdisjoint(test_samples)
