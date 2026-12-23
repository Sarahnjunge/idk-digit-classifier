from sklearn.datasets import load_digits
import numpy as np

def load_dataset():
    """Load the handwritten digits dataset."""

    digits = load_digits()

    X = digits.data
    y = digits.target

    return X, y


def validate_dataset(X, y):
    """Check that the raw dataset has the expected structure."""
    if not np.isfinite(X).all():
        raise ValueError("X contains non-finite values.")

    if (X < 0).any() or (X > 16).any():
        raise ValueError("Pixel values must be between 0 and 16.")
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")

    if X.shape[1] != 64:
        raise ValueError("Each image must contain 64 features.")

    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of samples.")

    if len(X) == 0:
        raise ValueError("The dataset cannot be empty.")

    if not ((y >= 0) & (y <= 9)).all():
        raise ValueError("Labels must be between 0 and 9.")

    return True


def split_known_unknown(X, y):
    """Separate known digits (0–7) from unknown digits (8–9)."""

    known_mask = y < 8

    X_known = X[known_mask]
    y_known = y[known_mask]

    X_unknown = X[~known_mask]
    y_unknown = y[~known_mask]

    return X_known, y_known, X_unknown, y_unknown