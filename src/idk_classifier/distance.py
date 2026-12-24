
from sklearn.neighbors import NearestNeighbors


def fit_distance_model(pipeline, X_train, n_neighbors=1):
    """Fit a nearest-neighbor distance model on known training data."""

    if n_neighbors < 1:
        raise ValueError("n_neighbors must be at least 1.")

    scaler = pipeline.named_steps["scale"]

    X_scaled = scaler.transform(X_train)

    distance_model = NearestNeighbors(
        n_neighbors=n_neighbors,
        metric="euclidean",
    )

    distance_model.fit(X_scaled)

    return distance_model


def calculate_distances(pipeline, distance_model, X):
    """Calculate distances to the nearest known training examples."""

    scaler = pipeline.named_steps["scale"]

    X_scaled = scaler.transform(X)

    distances, _ = distance_model.kneighbors(X_scaled)

    return distances[:, 0]
