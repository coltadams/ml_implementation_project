"""Random Forest classifier implemented with NumPy and CART ClassificationTree."""

from __future__ import annotations

import numpy as np

from .cart import ClassificationTree


class _RandomFeatureClassificationTree(ClassificationTree):
    """Internal CART ClassificationTree with per-split random feature subsampling."""

    def __init__(
        self,
        max_depth: int = 10,
        min_samples_split: int = 2,
        max_features: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(max_depth=max_depth, min_samples_split=min_samples_split)
        if max_features is not None and (
            isinstance(max_features, bool)
            or not isinstance(max_features, (int, np.integer))
            or int(max_features) <= 0
        ):
            raise ValueError("max_features must be None or a positive integer")
        self.max_features: int | None = (
            None if max_features is None else int(max_features)
        )
        self._rng: np.random.Generator = (
            rng if rng is not None else np.random.default_rng()
        )

    def _best_split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[int | None, float | None]:
        """Find best split using a random subset of ``max_features`` columns."""
        m, n = X.shape
        if m < self.min_samples_split:
            return None, None

        current_gini = self._calculate_gini(y)
        if current_gini == 0.0:
            return None, None

        if self.max_features is None or self.max_features >= n:
            feature_indices = np.arange(n)
        else:
            feature_indices = self._rng.choice(n, size=self.max_features, replace=False)

        best_gini_gain = 0.0
        best_idx: int | None = None
        best_thr: float | None = None

        for idx in feature_indices:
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
                    best_idx = int(idx)
                    best_thr = float(thr)

        return best_idx, best_thr


class RandomForest:
    """Random Forest classifier using bootstrapped CART trees and feature subsampling.

    Parameters
    ----------
    n_estimators : int, default=10
        The number of decision trees in the forest.
    max_depth : int, default=10
        The maximum depth of each individual tree.
    min_samples_split : int, default=2
        The minimum number of samples required to split an internal node.
    max_features : int or None, default=None
        Number of random features to consider when searching for the best split
        at each node. If None, defaults to ``max(1, int(np.sqrt(n_features)))``.
    random_state : int or None, default=None
        Optional random seed for reproducible bootstrapping and feature sampling.
    """

    def __init__(
        self,
        n_estimators: int = 10,
        max_depth: int = 10,
        min_samples_split: int = 2,
        max_features: int | None = None,
        random_state: int | None = None,
    ) -> None:
        if (
            isinstance(n_estimators, bool)
            or not isinstance(n_estimators, (int, np.integer))
            or int(n_estimators) <= 0
        ):
            raise ValueError("n_estimators must be a positive integer")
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
        if max_features is not None and (
            isinstance(max_features, bool)
            or not isinstance(max_features, (int, np.integer))
            or int(max_features) <= 0
        ):
            raise ValueError("max_features must be None or a positive integer")
        if random_state is not None and (
            isinstance(random_state, bool)
            or not isinstance(random_state, (int, np.integer))
        ):
            raise ValueError("random_state must be None or an integer")

        self.n_estimators: int = int(n_estimators)
        self.max_depth: int = int(max_depth)
        self.min_samples_split: int = int(min_samples_split)
        self.max_features: int | None = (
            None if max_features is None else int(max_features)
        )
        self.random_state: int | None = (
            None if random_state is None else int(random_state)
        )
        self.trees: list[_RandomFeatureClassificationTree] = []
        self._classes: np.ndarray | None = None
        self._n_features: int | None = None
        self._max_features_used: int | None = None
        self._rng: np.random.Generator = np.random.default_rng(self.random_state)

    @property
    def classes_(self) -> np.ndarray | None:
        """Sorted unique class labels observed during training."""
        return None if self._classes is None else self._classes.copy()

    def _bootstrap_sample(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Create a bootstrap sample of ``(X, y)`` drawn with replacement.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training data features.
        y : ndarray of shape (n_samples,)
            Target labels.

        Returns
        -------
        X_sample : ndarray
            Bootstrapped feature matrix.
        y_sample : ndarray
            Bootstrapped target vector.
        """
        n_samples = X.shape[0]
        indices = self._rng.integers(0, n_samples, size=n_samples)
        return X[indices], y[indices]

    def train(self, X: np.ndarray, y: np.ndarray) -> RandomForest:
        """Build the forest by training decision trees on bootstrapped samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training input features.
        y : array-like of shape (n_samples,)
            Target class labels.

        Returns
        -------
        self : RandomForest
            The fitted forest instance.
        """
        X_arr = ClassificationTree._validate_X(X)
        y_arr = ClassificationTree._validate_y(y, X_arr.shape[0])
        n_features = X_arr.shape[1]

        if self.max_features is not None and self.max_features > n_features:
            raise ValueError(
                f"max_features ({self.max_features}) cannot exceed the number of "
                f"features ({n_features})"
            )

        n_features_per_split = (
            max(1, int(np.sqrt(n_features)))
            if self.max_features is None
            else self.max_features
        )

        if self.random_state is not None:
            self._rng = np.random.default_rng(self.random_state)

        self.trees = []
        self._n_features = n_features
        self._classes = np.unique(y_arr)
        self._max_features_used = n_features_per_split

        for _ in range(self.n_estimators):
            X_sample, y_sample = self._bootstrap_sample(X_arr, y_arr)
            tree = _RandomFeatureClassificationTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=n_features_per_split,
                rng=self._rng,
            )
            tree.train(X_sample, y_sample)
            self.trees.append(tree)

        return self

    def train_with_data(self, X: np.ndarray, y: np.ndarray) -> RandomForest:
        """Alias for ``train`` matching the package estimator API."""
        return self.train(X, y)

    def fit(self, X: np.ndarray, y: np.ndarray) -> RandomForest:
        """Alias for ``train``."""
        return self.train(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels by majority vote across all trees in the forest.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
            Predicted class labels based on majority consensus.
        """
        if not self.trees or self._n_features is None:
            raise ValueError("Model must be trained before making predictions.")

        X_arr = ClassificationTree._validate_X(X, expected_features=self._n_features)
        tree_preds = np.array([tree.predict(X_arr) for tree in self.trees])

        predictions = []
        for i in range(X_arr.shape[0]):
            sample_preds = tree_preds[:, i]
            unique, counts = np.unique(sample_preds, return_counts=True)
            predictions.append(unique[int(np.argmax(counts))])

        return np.asarray(predictions)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities as ensemble tree-vote proportions.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        probabilities : ndarray of shape (n_samples, n_classes)
            Proportion of trees voting for each class in ``classes_``.
        """
        if not self.trees or self._n_features is None or self._classes is None:
            raise ValueError("Model must be trained before making predictions.")

        X_arr = ClassificationTree._validate_X(X, expected_features=self._n_features)
        tree_preds = np.array([tree.predict(X_arr) for tree in self.trees])

        probs = np.zeros((X_arr.shape[0], self._classes.shape[0]), dtype=float)
        for col_idx, cls in enumerate(self._classes):
            probs[:, col_idx] = np.mean(tree_preds == cls, axis=0)

        return probs

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return classification accuracy on ``(X, y)``."""
        preds = self.predict(X)
        y_arr = ClassificationTree._validate_y(y, preds.shape[0])
        return float(np.mean(preds == y_arr))
