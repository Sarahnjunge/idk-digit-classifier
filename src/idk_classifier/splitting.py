
import numpy as np
from sklearn.model_selection import train_test_split

from idk_classifier.data import validate_dataset


def split_dataset(X, y, random_state=42):
    """Create training, calibration, and test datasets.

    The classifier trains only on known digits (0–7).
    Calibration and test sets contain both known and unknown digits.
    """

    validate_dataset(X, y)

    known_mask = y < 8

    X_known = X[known_mask]
    y_known = y[known_mask]

    X_unknown = X[~known_mask]
    y_unknown = y[~known_mask]

    # Split known digits into training and remaining data.
    X_train, X_remaining, y_train, y_remaining = train_test_split(
        X_known,
        y_known,
        test_size=0.4,
        random_state=random_state,
        stratify=y_known,
    )

    # Divide remaining known digits equally between calibration and test.
    X_cal_known, X_test_known, y_cal_known, y_test_known = (
        train_test_split(
            X_remaining,
            y_remaining,
            test_size=0.5,
            random_state=random_state,
            stratify=y_remaining,
        )
    )

    # Unknown digits are never used for training.
    X_cal_unknown, X_test_unknown, y_cal_unknown, y_test_unknown = (
        train_test_split(
            X_unknown,
            y_unknown,
            test_size=0.5,
            random_state=random_state,
            stratify=y_unknown,
        )
    )

    # Combine known and unknown samples for calibration and testing.
    X_calibration = np.concatenate(
        [X_cal_known, X_cal_unknown]
    )
    y_calibration = np.concatenate(
        [y_cal_known, y_cal_unknown]
    )

    X_test = np.concatenate(
        [X_test_known, X_test_unknown]
    )
    y_test = np.concatenate(
        [y_test_known, y_test_unknown]
    )

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_calibration": X_calibration,
        "y_calibration": y_calibration,
        "X_test": X_test,
        "y_test": y_test,
    }
