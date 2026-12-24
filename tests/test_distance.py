import numpy as np
import pytest

from idk_classifier.data import load_dataset
from idk_classifier.splitting import split_dataset
from idk_classifier.training import train_model
from idk_classifier.distance import (
    fit_distance_model,
    calculate_distances,
)


def test_fit_distance_model():
    X, y = load_dataset()
    splits = split_dataset(X, y)

    model = train_model(splits["X_train"], splits["y_train"])
    distance_model = fit_distance_model(model, splits["X_train"])

    assert distance_model.n_neighbors == 1


def test_calculate_distances():
    X, y = load_dataset()
    splits = split_dataset(X, y)

    model = train_model(splits["X_train"], splits["y_train"])
    distance_model = fit_distance_model(model, splits["X_train"])

    distances = calculate_distances(
        model, distance_model, splits["X_calibration"]
    )

    assert distances.shape == (466,)
    assert np.isfinite(distances).all()
    assert (distances >= 0).all()


def test_training_samples_have_zero_nearest_distance():
    X, y = load_dataset()
    splits = split_dataset(X, y)

    model = train_model(splits["X_train"], splits["y_train"])
    distance_model = fit_distance_model(model, splits["X_train"])

    distances = calculate_distances(
        model, distance_model, splits["X_train"]
    )

    np.testing.assert_allclose(distances, 0.0, atol=1e-6)

def test_invalid_neighbor_count():
    X, y = load_dataset()
    splits = split_dataset(X, y)

    model = train_model(splits["X_train"], splits["y_train"])

    with pytest.raises(ValueError, match="at least 1"):
        fit_distance_model(
            model, splits["X_train"], n_neighbors=0
        )
