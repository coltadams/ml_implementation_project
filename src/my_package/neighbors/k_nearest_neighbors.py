"""K-Nearest Neighbors classifier implemented with NumPy."""

from __future__ import annotations

import numpy as np


class KNearestNeighbors:
    """K-Nearest Neighbors classifier using Euclidean distance.

    Parameters
    ----------
    k : int, default=5
        Positive number of nearest neighbors used for majority-vote prediction.

    Raises
    ------
    ValueError
        If ``k`` is not a positive integer.
    """

    def __init__(self, k: int = 5) -> None:
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) <= 0:
            raise ValueError("k must be a positive integer")

        self._k: int = int(k)
        self._X_train: np.ndarray | None = None
        self._y_train: np.ndarray | None = None
        self._classes: np.ndarray | None = None

    @property
    def k(self) -> int:
        """Number of nearest neighbors."""
        return self._k

    @property
    def classes_(self) -> np.ndarray | None:
        """Sorted unique class labels observed during training."""
        return None if self._classes is None else self._classes.copy()

    @staticmethod
    def _euclidean_distance(point1: np.ndarray, point2: np.ndarray) -> float:
        """Compute Euclidean distance between two feature vectors."""
        return float(np.linalg.norm(point1 - point2))

    @staticmethod
    def _validate_X(X: object, expected_features: int | None = None) -> np.ndarray:
        """Validate that X is a nonempty 2D finite float array."""
        try:
            X_arr = np.asarray(X, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("X must be convertible to a 2D numeric array") from exc

        if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
            raise ValueError("X must be a nonempty 2D array with at least one feature")
        if not np.isfinite(X_arr).all():
            raise ValueError("X must contain only finite values")
        if expected_features is not None and X_arr.shape[1] != expected_features:
            raise ValueError(
                f"Expected {expected_features} features, got {X_arr.shape[1]}."
            )
        return X_arr

    @staticmethod
    def _validate_y(y: object, n_samples: int) -> np.ndarray:
        """Validate 1D class label array y."""
        y_arr = np.asarray(y)
        if y_arr.ndim != 1 or y_arr.shape[0] != n_samples:
            raise ValueError("X must be 2D and have the same number of rows as 1D y")
        if y_arr.shape[0] == 0:
            raise ValueError("y must be nonempty")
        if y_arr.dtype.kind in {"f", "c"} and not np.isfinite(y_arr).all():
            raise ValueError("y must contain only finite values")
        if y_arr.dtype == object and any(
            val is None or (isinstance(val, float) and np.isnan(val)) for val in y_arr
        ):
            raise ValueError("y must not contain None or NaN values")
        return y_arr

    def _get_neighbor_labels(self, point: np.ndarray) -> np.ndarray:
        """Return class labels of the k training points closest to ``point``."""
        assert self._X_train is not None and self._y_train is not None
        distances = np.array(
            [
                self._euclidean_distance(point, train_point)
                for train_point in self._X_train
            ],
            dtype=float,
        )
        nearest_indices = np.argsort(distances)[: self._k]
        return self._y_train[nearest_indices]

    def train_with_data(self, X: np.ndarray, y: np.ndarray) -> KNearestNeighbors:
        """Store validated training features and class labels for KNN lookup.

        Parameters
        ----------
        X : np.ndarray
            Two-dimensional feature matrix of shape (n_samples, n_features).
        y : np.ndarray
            One-dimensional class label array of shape (n_samples,).

        Returns
        -------
        KNearestNeighbors
            The fitted classifier instance.

        Raises
        ------
        ValueError
            If X or y are invalid or if ``k`` exceeds the number of training rows.
        """
        X_arr = self._validate_X(X)
        n_samples = X_arr.shape[0]
        if self._k > n_samples:
            raise ValueError(
                f"k ({self._k}) cannot exceed the number of training samples ({n_samples})"
            )

        y_arr = self._validate_y(y, n_samples)
        self._X_train = X_arr.copy()
        self._y_train = y_arr.copy()
        self._classes = np.unique(y_arr)
        return self

    def fit(self, X: np.ndarray, y: np.ndarray) -> KNearestNeighbors:
        """Alias for ``train_with_data``."""
        return self.train_with_data(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for ``X`` by majority vote among ``k`` nearest neighbors.

        Parameters
        ----------
        X : np.ndarray
            Input feature matrix of shape (n_samples, n_features).

        Returns
        -------
        np.ndarray
            Predicted class labels of shape (n_samples,).

        Raises
        ------
        ValueError
            If the model is not trained or ``X`` has an invalid shape or values.
        """
        if self._X_train is None or self._y_train is None:
            raise ValueError("Model must be trained before making predictions.")

        X_arr = self._validate_X(X, expected_features=self._X_train.shape[1])

        preds = []
        for point in X_arr:
            neighbor_labels = self._get_neighbor_labels(point)
            values, counts = np.unique(neighbor_labels, return_counts=True)
            preds.append(values[int(np.argmax(counts))])
        return np.asarray(preds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities as neighbor vote proportions.

        Parameters
        ----------
        X : np.ndarray
            Input feature matrix of shape (n_samples, n_features).

        Returns
        -------
        np.ndarray
            Probability matrix of shape (n_samples, n_classes) aligned with ``classes_``.

        Raises
        ------
        ValueError
            If the model is untrained or ``X`` is invalid.
        """
        if self._X_train is None or self._y_train is None or self._classes is None:
            raise ValueError("Model must be trained before making predictions.")

        X_arr = self._validate_X(X, expected_features=self._X_train.shape[1])
        probs = np.zeros((X_arr.shape[0], self._classes.shape[0]), dtype=float)

        for row_idx, point in enumerate(X_arr):
            neighbor_labels = self._get_neighbor_labels(point)
            for col_idx, cls in enumerate(self._classes):
                probs[row_idx, col_idx] = np.mean(neighbor_labels == cls)

        return probs

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return classification accuracy on ``(X, y)``."""
        y_arr = np.asarray(y)
        preds = self.predict(X)
        if y_arr.ndim != 1 or y_arr.shape[0] != preds.shape[0]:
            raise ValueError("y must be 1D with the same number of rows as X")
        return float(np.mean(preds == y_arr))
