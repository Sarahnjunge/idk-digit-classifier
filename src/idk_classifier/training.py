from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(max_iter=1000):
    """Create the preprocessing and classification pipeline."""

    return Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=max_iter)),
    ])


def train_model(X_train, y_train, max_iter=1000):
    """Fit the classification pipeline on training data."""

    pipeline = build_pipeline(max_iter=max_iter)
    pipeline.fit(X_train, y_train)

    return pipeline
