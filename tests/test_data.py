import numpy as np
import pytest

from idk_classifier.data import (
    load_dataset,
    validate_dataset,
    split_known_unknown,
)


def test_load_dataset():
    X, y = load_dataset()

    assert X.shape == (1797, 64)
    assert y.shape == (1797,)


def test_validate_dataset():
    X, y = load_dataset()

    assert validate_dataset(X, y) is True


def test_split_known_unknown():
    X, y = load_dataset()

    X_known, y_known, X_unknown, y_unknown = split_known_unknown(X, y)

    assert set(y_known) == set(range(8))
    assert set(y_unknown) == {8, 9}
    assert len(X_known) + len(X_unknown) == len(X)


def test_reject_nan():
    X = np.zeros((2, 64))
    y = np.array([0, 1])

    X[0, 0] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        validate_dataset(X, y)


def test_reject_invalid_pixel_values():
    X = np.zeros((2, 64))
    y = np.array([0, 1])

    X[0, 0] = 20

    with pytest.raises(ValueError, match="between 0 and 16"):
        validate_dataset(X, y)