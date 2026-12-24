from sklearn.datasets import load_digits
import numpy as np

def load_dataset():
    """Load the handwritten digits dataset."""

    digits = load_digits()

    X = digits.data
    y = digits.target

    return X, y



def validate_dataset(X, y):
    """Check that the dataset has the expected structure."""

    X = np.asarray(X)
    y = np.asarray(y)

    # 1. Check dimensions
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")

    if y.ndim != 1:
        raise ValueError("y must be a one-dimensional array.")

    # 2. Check feature and sample counts
    if X.shape[1] != 64:
        raise ValueError("Each image must contain 64 features.")

    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of samples.")

    if len(X) == 0:
        raise ValueError("The dataset cannot be empty.")

    # 3. Check data types
    if not np.issubdtype(X.dtype, np.number):
        raise ValueError("X must contain numeric values.")

    if not np.issubdtype(y.dtype, np.number):
        raise ValueError("y must contain numeric labels.")

    # 4. Check finite values
    if not np.isfinite(X).all():
        raise ValueError("X contains non-finite values.")

    if not np.isfinite(y).all():
        raise ValueError("y contains non-finite values.")

    # 5. Check pixel range
    if (X < 0).any() or (X > 16).any():
        raise ValueError("Pixel values must be between 0 and 16.")

    # 6. Check label validity
    if not np.equal(y, np.floor(y)).all():
        raise ValueError("Labels must be integers.")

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
