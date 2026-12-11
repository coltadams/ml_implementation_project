"""Classification and Regression Trees (CART) implemented with NumPy."""

from __future__ import annotations

import numpy as np


class _BaseDecisionTree:
    """Shared validation and tree-traversal logic for CART estimators."""

    def __init__(self, max_depth: int = 5, min_samples_split: int = 2) -> None:
        if (
            isinstance(max_depth, bool)
            or not isinstance(max_depth, (int, np.integer))
            or int(max_depth) < 0
        ):
            raise ValueError("max_depth must be a non-negative integer")
        if (
            isinstance(min_samples_split, bool)
            or not isinstance(min_samples_split, (int, np.integer))
            or int(min_samples_split) < 2
        ):
            raise ValueError("min_samples_split must be an integer >= 2")

        self.max_depth: int = int(max_depth)
        self.min_samples_split: int = int(min_samples_split)
        self.tree: dict | None = None
        self._n_features: int | None = None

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

    def _predict_node(self, inputs: np.ndarray, node: dict) -> dict:
        """Recursively traverse ``node`` down to the matching leaf dictionary."""
        if "feature_index" not in node:
            return node
        if inputs[node["feature_index"]] <= node["threshold"]:
            return self._predict_node(inputs, node["left"])
        return self._predict_node(inputs, node["right"])

    def _predict_one(self, inputs: np.ndarray, node: dict):
        """Recursively traverse the tree to predict a value for one sample."""
        return self._predict_node(inputs, node)["value"]


class RegressionTree(_BaseDecisionTree):
    """CART Regression Tree minimizing variance (MSE) at each split.

    Parameters
    ----------
    max_depth : int, default=5
        The maximum depth of the tree. Limits the number of splits to prevent overfitting.
    min_samples_split : int, default=2
        The minimum number of samples required to split an internal node.
    """

    @staticmethod
    def _validate_y(y: object, n_samples: int) -> np.ndarray:
        """Validate 1D finite numeric target array y."""
        y_arr = np.asarray(y)
        if y_arr.ndim != 1 or y_arr.shape[0] != n_samples:
            raise ValueError("X must be 2D and have the same number of rows as 1D y")
        if y_arr.shape[0] == 0:
            raise ValueError("y must be nonempty")
        try:
            y_float = np.asarray(y_arr, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Regression targets y must be numeric") from exc
        if not np.isfinite(y_float).all():
            raise ValueError("y must contain only finite values")
        return y_float

    def _calculate_variance(self, y: np.ndarray) -> float:
        """Computes the variance of the target labels for a given set."""
        if len(y) == 0:
            return 0.0
        return float(np.var(y))

    def _best_split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[int | None, float | None]:
        """Finds the feature and threshold that maximize variance reduction.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            The training data features.
        y : ndarray of shape (n_samples,)
            The continuous target values.

        Returns
        -------
        best_idx : int or None
            Index of the feature to split on.
        best_thr : float or None
            Threshold value for the split.
        """
        m, n = X.shape
        if m < self.min_samples_split:
            return None, None

        best_var_reduction = 0.0
        best_idx: int | None = None
        best_thr: float | None = None
        current_var = self._calculate_variance(y)

        if current_var == 0.0:
            return None, None

        for idx in range(n):
            thresholds = np.unique(X[:, idx])
            for thr in thresholds:
                left_indices = X[:, idx] <= thr
                y_left, y_right = y[left_indices], y[~left_indices]

                if len(y_left) == 0 or len(y_right) == 0:
                    continue

                n_l, n_r = len(y_left), len(y_right)
                weighted_var = (n_l / m) * self._calculate_variance(y_left) + (
                    n_r / m
                ) * self._calculate_variance(y_right)

                var_reduction = current_var - weighted_var

                if var_reduction > best_var_reduction:
                    best_var_reduction = var_reduction
                    best_idx = idx
                    best_thr = float(thr)

        return best_idx, best_thr

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> dict:
        """Recursively builds the regression tree by splitting nodes."""
        value = float(np.mean(y))
        node: dict = {"value": value}

        if depth < self.max_depth:
            idx, thr = self._best_split(X, y)
            if idx is not None and thr is not None:
                indices_left = X[:, idx] <= thr
                node["feature_index"] = idx
                node["threshold"] = thr
                node["left"] = self._build_tree(
                    X[indices_left], y[indices_left], depth + 1
                )
                node["right"] = self._build_tree(
                    X[~indices_left], y[~indices_left], depth + 1
                )
        return node

    def train(self, X: np.ndarray, y: np.ndarray) -> RegressionTree:
        """Builds the regression tree using the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Continuous target values.

        Returns
        -------
        self : RegressionTree
        """
        X_arr = self._validate_X(X)
        y_arr = self._validate_y(y, X_arr.shape[0])
        self._n_features = X_arr.shape[1]
        self.tree = self._build_tree(X_arr, y_arr)
        return self

    def train_with_data(self, X: np.ndarray, y: np.ndarray) -> RegressionTree:
        """Alias for ``train`` matching the package estimator API."""
        return self.train(X, y)

    def fit(self, X: np.ndarray, y: np.ndarray) -> RegressionTree:
        """Alias for ``train``."""
        return self.train(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicts regression values for the provided samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
            The predicted continuous values.
        """
        if self.tree is None or self._n_features is None:
            raise ValueError("Model must be trained before making predictions.")
        X_arr = self._validate_X(X, expected_features=self._n_features)
        return np.array(
            [self._predict_one(inputs, self.tree) for inputs in X_arr],
            dtype=float,
        )

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return the coefficient of determination (R^2) on ``(X, y)``."""
        preds = self.predict(X)
        y_arr = self._validate_y(y, preds.shape[0])
        ss_res = float(np.sum((y_arr - preds) ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        if ss_tot == 0.0:
            return 1.0 if ss_res == 0.0 else 0.0
        return 1.0 - ss_res / ss_tot


class ClassificationTree(_BaseDecisionTree):
    """CART Classification Tree minimizing Gini impurity at each split.

    Parameters
    ----------
    max_depth : int, default=5
        The maximum depth of the tree. Limits the number of splits to prevent overfitting.
    min_samples_split : int, default=2
        The minimum number of samples required to split an internal node.
    """

    def __init__(self, max_depth: int = 5, min_samples_split: int = 2) -> None:
        super().__init__(max_depth=max_depth, min_samples_split=min_samples_split)
        self._classes: np.ndarray | None = None

    @property
    def classes_(self) -> np.ndarray | None:
        """Sorted unique class labels observed during training."""
        return None if self._classes is None else self._classes.copy()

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

    def _calculate_gini(self, y: np.ndarray) -> float:
        """Computes the Gini impurity of class labels ``y``."""
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return float(1.0 - np.sum(probs**2))

    def _best_split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[int | None, float | None]:
        """Finds the feature and threshold that maximize Gini impurity reduction.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            The training data features.
        y : ndarray of shape (n_samples,)
            The class labels.

        Returns
        -------
        best_idx : int or None
            Index of the feature to split on.
        best_thr : float or None
            Threshold value for the split.
        """
        m, n = X.shape
        if m < self.min_samples_split:
            return None, None

        best_gini_gain = 0.0
        best_idx: int | None = None
        best_thr: float | None = None
        current_gini = self._calculate_gini(y)

        if current_gini == 0.0:
            return None, None

        for idx in range(n):
            thresholds = np.unique(X[:, idx])
            for thr in thresholds:
                left_indices = X[:, idx] <= thr
                y_left, y_right = y[left_indices], y[~left_indices]

                if len(y_left) == 0 or len(y_right) == 0:
                    continue

                n_l, n_r = len(y_left), len(y_right)
                weighted_gini = (n_l / m) * self._calculate_gini(y_left) + (
                    n_r / m
                ) * self._calculate_gini(y_right)

                gini_gain = current_gini - weighted_gini

                if gini_gain > best_gini_gain:
                    best_gini_gain = gini_gain
                    best_idx = idx
                    best_thr = float(thr)

        return best_idx, best_thr

    def _leaf_stats(self, y: np.ndarray) -> tuple[object, np.ndarray]:
        """Return majority class label and class probability vector for ``y``."""
        assert self._classes is not None
        counts = np.array([np.sum(y == cls) for cls in self._classes], dtype=float)
        proba = counts / len(y)
        majority_class = self._classes[int(np.argmax(counts))]
        return majority_class, proba

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> dict:
        """Recursively builds the classification tree by splitting nodes."""
        value, proba = self._leaf_stats(y)
        node: dict = {"value": value, "proba": proba}

        if depth < self.max_depth:
            idx, thr = self._best_split(X, y)
            if idx is not None and thr is not None:
                indices_left = X[:, idx] <= thr
                node["feature_index"] = idx
                node["threshold"] = thr
                node["left"] = self._build_tree(
                    X[indices_left], y[indices_left], depth + 1
                )
                node["right"] = self._build_tree(
                    X[~indices_left], y[~indices_left], depth + 1
                )
        return node

    def train(self, X: np.ndarray, y: np.ndarray) -> ClassificationTree:
        """Builds the classification tree using the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Class labels.

        Returns
        -------
        self : ClassificationTree
        """
        X_arr = self._validate_X(X)
        y_arr = self._validate_y(y, X_arr.shape[0])
        self._n_features = X_arr.shape[1]
        self._classes = np.unique(y_arr)
        self.tree = self._build_tree(X_arr, y_arr)
        return self

    def train_with_data(self, X: np.ndarray, y: np.ndarray) -> ClassificationTree:
        """Alias for ``train`` matching the package estimator API."""
        return self.train(X, y)

    def fit(self, X: np.ndarray, y: np.ndarray) -> ClassificationTree:
        """Alias for ``train``."""
        return self.train(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicts class labels for the provided samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
            The predicted class labels.
        """
        if self.tree is None or self._n_features is None:
            raise ValueError("Model must be trained before making predictions.")
        X_arr = self._validate_X(X, expected_features=self._n_features)
        return np.array([self._predict_one(inputs, self.tree) for inputs in X_arr])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predicts class probabilities for the provided samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        probabilities : ndarray of shape (n_samples, n_classes)
            Leaf class proportions aligned with ``classes_``.
        """
        if self.tree is None or self._n_features is None or self._classes is None:
            raise ValueError("Model must be trained before making predictions.")
        X_arr = self._validate_X(X, expected_features=self._n_features)
        return np.vstack(
            [self._predict_node(inputs, self.tree)["proba"] for inputs in X_arr]
        )

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return classification accuracy on ``(X, y)``."""
        preds = self.predict(X)
        y_arr = self._validate_y(y, preds.shape[0])
        return float(np.mean(preds == y_arr))
