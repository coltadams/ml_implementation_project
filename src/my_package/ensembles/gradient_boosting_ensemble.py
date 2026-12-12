"""Gradient Boosting ensemble implementations using NumPy and CART regression trees.

Implements stagewise additive optimization in function space:
    F_M(x) = F_0(x) + sum_{m=1}^{M} learning_rate * h_m(x)

Provides:
- ``GradientBoostingRegressor`` (alias ``SquaredErrorGradientBoostingRegressor``):
  Squared-error gradient boosting fitting shallow regression trees to residuals
  r_im = y_i - F_{m-1}(x_i).
- ``GradientBoostingClassifier``:
  Logistic / cross-entropy gradient boosting (binary and multiclass) fitting
  shallow regression trees to probability pseudo-residuals y_i - p_i with
  Newton-Raphson leaf value updates.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from ..trees.cart import RegressionTree as _BaseRegressionTree


def _validate_X(X: Any, expected_features: int | None = None) -> np.ndarray:
    """Validate and convert feature matrix ``X`` to a finite 2D float ndarray."""
    try:
        X_arr = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("X must be a 2D array-like of numeric values.") from exc

    if X_arr.ndim != 2:
        raise ValueError(f"X must be a 2D array, got shape {X_arr.shape}.")
    if X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError("X must have at least one sample and one feature.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X must contain only finite numeric values.")
    if expected_features is not None and X_arr.shape[1] != expected_features:
        raise ValueError(
            f"Expected X to have {expected_features} features, got {X_arr.shape[1]}."
        )
    return X_arr


def _validate_y_regression(y: Any, expected_samples: int) -> np.ndarray:
    """Validate and convert continuous target vector ``y`` to a finite 1D float array."""
    try:
        y_arr = np.asarray(y, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("y must be a 1D array-like of numeric values.") from exc

    if y_arr.ndim != 1:
        raise ValueError(f"y must be a 1D array, got shape {y_arr.shape}.")
    if y_arr.shape[0] != expected_samples:
        raise ValueError(
            f"y length ({y_arr.shape[0]}) must match number of samples in X ({expected_samples})."
        )
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("y must contain only finite numeric values.")
    return y_arr


def _validate_y_classification(y: Any, expected_samples: int) -> np.ndarray:
    """Validate and convert classification target vector ``y`` to a 1D array."""
    y_arr = np.asarray(y)
    if y_arr.ndim != 1:
        raise ValueError(f"y must be a 1D array, got shape {y_arr.shape}.")
    if y_arr.shape[0] != expected_samples:
        raise ValueError(
            f"y length ({y_arr.shape[0]}) must match number of samples in X ({expected_samples})."
        )
    if y_arr.shape[0] == 0:
        raise ValueError("y must not be empty.")
    return y_arr


def _validate_int_param(
    value: Any, name: str, *, min_value: int, allow_none: bool = False
) -> int | None:
    """Validate an integer hyperparameter (rejecting booleans and floats)."""
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be an integer >= {min_value}.")
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer >= {min_value}.")
    int_val = int(value)
    if int_val < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}.")
    return int_val


def _validate_float_param(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
    allow_none: bool = False,
) -> float | None:
    """Validate a finite floating-point hyperparameter within optional bounds."""
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must be a finite float.")
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite float.")
    float_val = float(value)
    if not np.isfinite(float_val):
        raise ValueError(f"{name} must be a finite float.")
    if min_value is not None:
        if strict_min and float_val <= min_value:
            raise ValueError(f"{name} must be > {min_value}.")
        if not strict_min and float_val < min_value:
            raise ValueError(f"{name} must be >= {min_value}.")
    if max_value is not None:
        if strict_max and float_val >= max_value:
            raise ValueError(f"{name} must be < {max_value}.")
        if not strict_max and float_val > max_value:
            raise ValueError(f"{name} must be <= {max_value}.")
    return float_val


class _BoostedRegressionTree(_BaseRegressionTree):
    """Weak CART regression tree supporting ``min_samples_leaf`` and leaf updates.

    Subclasses ``RegressionTree`` from ``cart.py`` when available so trees fit
    naturally into the package hierarchy, while adding exact vectorized
    variance-reduction split search, ``min_samples_leaf`` regularization,
    and optional custom leaf value computation (e.g., Newton-Raphson updates
    for log-loss gradient boosting).
    """

    def __init__(
        self,
        max_depth: int = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
    ) -> None:
        if _BaseRegressionTree is not object:
            super().__init__(max_depth=max_depth, min_samples_split=min_samples_split)
        else:
            self.max_depth = int(max_depth)
            self.min_samples_split = int(min_samples_split)
            self.tree = None

        self.min_samples_leaf: int = int(min_samples_leaf)
        self.feature_gains_: np.ndarray | None = None
        self._n_features: int | None = None

    def _find_best_split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[int | None, float | None, float]:
        """Return ``(feature_idx, threshold, sse_reduction)`` maximizing SSE reduction."""
        m, n = X.shape
        if m < self.min_samples_split or m < 2 * self.min_samples_leaf:
            return None, None, 0.0

        y_centered = y - np.mean(y)
        total_sse = float(np.dot(y_centered, y_centered))
        if total_sse <= 1e-15:
            return None, None, 0.0

        best_gain = 0.0
        best_idx: int | None = None
        best_thr: float | None = None

        min_leaf = self.min_samples_leaf
        counts_left = np.arange(1, m, dtype=float)
        counts_right = m - counts_left
        # Only indices where both left and right partitions have >= min_samples_leaf
        leaf_mask = (counts_left >= min_leaf) & (counts_right >= min_leaf)

        for idx in range(n):
            col = X[:, idx]
            order = np.argsort(col, kind="mergesort")
            x_sorted = col[order]
            if x_sorted[0] == x_sorted[-1]:
                continue

            y_sorted = y_centered[order]
            valid_splits = leaf_mask & (x_sorted[:-1] < x_sorted[1:])
            if not np.any(valid_splits):
                continue

            # For centered targets (S_L + S_R = 0), SSE reduction is:
            # S_L^2 / n_L + S_R^2 / n_R = m * S_L^2 / (n_L * n_R).
            sum_left = np.cumsum(y_sorted)[:-1]
            sse_gains = (m * (sum_left**2)) / (counts_left * counts_right)
            sse_gains = np.where(valid_splits, sse_gains, -1.0)

            best_pos = int(np.argmax(sse_gains))
            gain = float(sse_gains[best_pos])
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_idx = idx
                best_thr = float(0.5 * (x_sorted[best_pos] + x_sorted[best_pos + 1]))

        return best_idx, best_thr, best_gain

    def _build_boosted_tree(
        self,
        X: np.ndarray,
        y: np.ndarray,
        depth: int,
        leaf_value_fn: Any = None,
        sample_indices: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Recursively construct tree nodes with optional custom leaf values."""
        n_samples = X.shape[0]
        if depth >= self.max_depth or n_samples < self.min_samples_split:
            val = (
                float(leaf_value_fn(y, sample_indices))
                if leaf_value_fn is not None
                else float(np.mean(y))
            )
            return {"value": val}

        feat_idx, thr, gain = self._find_best_split(X, y)
        if feat_idx is None or thr is None:
            val = (
                float(leaf_value_fn(y, sample_indices))
                if leaf_value_fn is not None
                else float(np.mean(y))
            )
            return {"value": val}

        assert self.feature_gains_ is not None
        self.feature_gains_[feat_idx] += gain

        left_mask = X[:, feat_idx] <= thr
        right_mask = ~left_mask
        left_idx = sample_indices[left_mask] if sample_indices is not None else None
        right_idx = sample_indices[right_mask] if sample_indices is not None else None

        return {
            "feature": feat_idx,
            "threshold": thr,
            "left": self._build_boosted_tree(
                X[left_mask], y[left_mask], depth + 1, leaf_value_fn, left_idx
            ),
            "right": self._build_boosted_tree(
                X[right_mask], y[right_mask], depth + 1, leaf_value_fn, right_idx
            ),
        }

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        leaf_value_fn: Any = None,
    ) -> _BoostedRegressionTree:
        """Fit the weak regression tree to ``(X, y)``."""
        X_arr = _validate_X(X)
        y_arr = _validate_y_regression(y, X_arr.shape[0])
        self._n_features = X_arr.shape[1]
        self.feature_gains_ = np.zeros(self._n_features, dtype=float)
        indices = np.arange(X_arr.shape[0]) if leaf_value_fn is not None else None
        self.tree = self._build_boosted_tree(
            X_arr, y_arr, depth=0, leaf_value_fn=leaf_value_fn, sample_indices=indices
        )
        return self

    def fit(self, X: np.ndarray, y: np.ndarray) -> _BoostedRegressionTree:
        """Alias for ``train``."""
        return self.train(X, y)

    def train_with_data(self, X: np.ndarray, y: np.ndarray) -> _BoostedRegressionTree:
        """Alias for ``train``."""
        return self.train(X, y)

    def _predict_batch(self, X: np.ndarray, node: dict[str, Any]) -> np.ndarray:
        """Vectorized tree evaluation over all rows of ``X``."""
        if "value" in node:
            return np.full(X.shape[0], node["value"], dtype=float)

        preds = np.empty(X.shape[0], dtype=float)
        left_mask = X[:, node["feature"]] <= node["threshold"]
        if np.any(left_mask):
            preds[left_mask] = self._predict_batch(X[left_mask], node["left"])
        if np.any(~left_mask):
            preds[~left_mask] = self._predict_batch(X[~left_mask], node["right"])
        return preds

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict numeric values for each row in ``X``."""
        if self.tree is None or self._n_features is None:
            raise ValueError("Tree must be trained before making predictions.")
        X_arr = _validate_X(X, expected_features=self._n_features)
        return self._predict_batch(X_arr, self.tree)


class GradientBoostingRegressor:
    """Stagewise squared-error Gradient Boosting regressor.

    Constructs an additive ensemble of shallow regression trees:
        F_M(x) = F_0 + sum_{m=1}^{M} learning_rate * h_m(x)

    where F_0 is the training target mean and each tree h_m approximates the
    negative gradient (ordinary residual) r_im = y_i - F_{m-1}(x_i) under
    half squared-error loss L(y, f) = 0.5 * (y - f)^2.

    Parameters
    ----------
    n_estimators : int, default=100
        Maximum number of boosting stages (trees) to fit.
    learning_rate : float, default=0.1
        Shrinkage parameter nu in (0, 1] scaling each tree's contribution.
    max_depth : int, default=3
        Maximum depth of each weak regression tree.
    min_samples_split : int, default=2
        Minimum number of samples required to split an internal node.
    min_samples_leaf : int, default=1
        Minimum number of samples required in each leaf node.
    subsample : float, default=1.0
        Fraction of training rows sampled without replacement at each stage
        (values < 1.0 enable stochastic gradient boosting).
    validation_fraction : float or None, default=None
        Fraction of training data reserved inside the training boundary for
        monitoring validation loss and optional early stopping. If
        ``n_iter_no_change`` is set and ``validation_fraction`` is None,
        defaults to 0.1.
    n_iter_no_change : int or None, default=None
        Number of consecutive stages without validation MSE improvement
        greater than ``tol`` before stopping early. If None, early stopping
        is disabled and all ``n_estimators`` stages are fit.
    tol : float, default=1e-4
        Minimum validation MSE decrease to count as an improvement for early
        stopping.
    random_state : int or None, default=None
        Optional random seed for reproducible subsampling and internal
        validation splits.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        validation_fraction: float | None = None,
        n_iter_no_change: int | None = None,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators: int = _validate_int_param(
            n_estimators, "n_estimators", min_value=1
        )  # type: ignore[assignment]
        self.learning_rate: float = _validate_float_param(
            learning_rate,
            "learning_rate",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
        )  # type: ignore[assignment]
        self.max_depth: int = _validate_int_param(max_depth, "max_depth", min_value=0)  # type: ignore[assignment]
        self.min_samples_split: int = _validate_int_param(
            min_samples_split, "min_samples_split", min_value=2
        )  # type: ignore[assignment]
        self.min_samples_leaf: int = _validate_int_param(
            min_samples_leaf, "min_samples_leaf", min_value=1
        )  # type: ignore[assignment]
        self.subsample: float = _validate_float_param(
            subsample,
            "subsample",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
        )  # type: ignore[assignment]
        self.validation_fraction: float | None = _validate_float_param(
            validation_fraction,
            "validation_fraction",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
            strict_max=True,
            allow_none=True,
        )
        self.n_iter_no_change: int | None = _validate_int_param(
            n_iter_no_change, "n_iter_no_change", min_value=1, allow_none=True
        )
        self.tol: float = _validate_float_param(tol, "tol", min_value=0.0)  # type: ignore[assignment]
        if random_state is not None and (
            isinstance(random_state, bool)
            or not isinstance(random_state, (int, np.integer))
        ):
            raise ValueError("random_state must be None or an integer.")
        self.random_state: int | None = (
            None if random_state is None else int(random_state)
        )

        # Fitted state
        self.init_prediction_: float | None = None
        self.estimators_: list[_BoostedRegressionTree] = []
        self.training_loss_: np.ndarray | None = None
        self.validation_loss_: np.ndarray | None = None
        self.n_estimators_: int = 0
        self.feature_importances_: np.ndarray | None = None
        self._n_features: int | None = None

    @property
    def trees(self) -> list[_BoostedRegressionTree]:
        """Alias for ``estimators_`` matching ``RandomForest.trees``."""
        return self.estimators_

    def _split_train_validation(
        self,
        X: np.ndarray,
        y: np.ndarray,
        val_frac: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split training data inside the training boundary for validation monitoring."""
        n_samples = X.shape[0]
        n_val = max(1, round(n_samples * val_frac))
        if n_samples - n_val < 2:
            raise ValueError(
                "Not enough samples to create an internal validation split; "
                "reduce validation_fraction or provide more training rows."
            )
        perm = rng.permutation(n_samples)
        val_idx = perm[:n_val]
        fit_idx = perm[n_val:]
        return X[fit_idx], y[fit_idx], X[val_idx], y[val_idx]

    def train(self, X: np.ndarray, y: np.ndarray) -> GradientBoostingRegressor:
        """Fit the gradient boosting regressor stagewise on ``(X, y)``."""
        X_arr = _validate_X(X)
        y_arr = _validate_y_regression(y, X_arr.shape[0])
        rng = np.random.default_rng(self.random_state)

        use_val = (
            self.n_iter_no_change is not None or self.validation_fraction is not None
        )
        if use_val:
            val_frac = (
                0.1 if self.validation_fraction is None else self.validation_fraction
            )
            X_fit, y_fit, X_val, y_val = self._split_train_validation(
                X_arr, y_arr, val_frac, rng
            )
        else:
            X_fit, y_fit = X_arr, y_arr
            X_val, y_val = None, None

        n_fit, n_features = X_fit.shape
        self._n_features = n_features
        self.init_prediction_ = float(np.mean(y_fit))

        train_preds = np.full(n_fit, self.init_prediction_, dtype=float)
        val_preds = (
            np.full(X_val.shape[0], self.init_prediction_, dtype=float)
            if X_val is not None
            else None
        )

        estimators: list[_BoostedRegressionTree] = []
        train_losses: list[float] = []
        val_losses: list[float] = []

        best_val_loss = float("inf")
        best_stage = 0
        no_improve_count = 0

        subsample_size = max(1, round(self.subsample * n_fit))

        for stage in range(1, self.n_estimators + 1):
            # Negative gradient of L(y, f) = 0.5 * (y - f)^2 is r = y - f
            residuals = y_fit - train_preds

            if self.subsample < 1.0 and subsample_size < n_fit:
                row_idx = rng.choice(n_fit, size=subsample_size, replace=False)
                X_stage, r_stage = X_fit[row_idx], residuals[row_idx]
            else:
                X_stage, r_stage = X_fit, residuals

            tree = _BoostedRegressionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
            )
            tree.train(X_stage, r_stage)
            estimators.append(tree)

            train_preds = train_preds + self.learning_rate * tree.predict(X_fit)
            train_mse = float(np.mean((y_fit - train_preds) ** 2))
            train_losses.append(train_mse)

            if X_val is not None and y_val is not None and val_preds is not None:
                val_preds = val_preds + self.learning_rate * tree.predict(X_val)
                val_mse = float(np.mean((y_val - val_preds) ** 2))
                val_losses.append(val_mse)

                if val_mse < best_val_loss - self.tol:
                    best_val_loss = val_mse
                    best_stage = stage
                    no_improve_count = 0
                else:
                    no_improve_count += 1

                if (
                    self.n_iter_no_change is not None
                    and no_improve_count >= self.n_iter_no_change
                ):
                    break

        if self.n_iter_no_change is not None and best_stage > 0:
            estimators = estimators[:best_stage]
            train_losses = train_losses[:best_stage]
            val_losses = val_losses[:best_stage]

        self.estimators_ = estimators
        self.n_estimators_ = len(estimators)
        self.training_loss_ = np.asarray(train_losses, dtype=float)
        self.validation_loss_ = np.asarray(val_losses, dtype=float) if use_val else None

        # Normalized feature importances from accumulated SSE reductions
        total_gains = np.zeros(n_features, dtype=float)
        for tree in self.estimators_:
            if tree.feature_gains_ is not None:
                total_gains += tree.feature_gains_
        gain_sum = float(np.sum(total_gains))
        self.feature_importances_ = (
            total_gains / gain_sum if gain_sum > 0.0 else total_gains
        )

        return self

    def train_with_data(
        self, X: np.ndarray, y: np.ndarray
    ) -> GradientBoostingRegressor:
        """Alias for ``train`` matching the package estimator API."""
        return self.train(X, y)

    def fit(self, X: np.ndarray, y: np.ndarray) -> GradientBoostingRegressor:
        """Alias for ``train`` matching scikit-learn and course notebooks."""
        return self.train(X, y)

    def _check_is_fitted(self) -> None:
        if (
            self.init_prediction_ is None
            or self._n_features is None
            or not self.estimators_
        ):
            raise ValueError("Model must be trained before making predictions.")

    def staged_predict(self, X: np.ndarray) -> Iterator[np.ndarray]:
        """Yield cumulative predictions after each boosting stage 1..M."""
        self._check_is_fitted()
        X_arr = _validate_X(X, expected_features=self._n_features)
        assert self.init_prediction_ is not None

        preds = np.full(X_arr.shape[0], self.init_prediction_, dtype=float)
        for tree in self.estimators_:
            preds = preds + self.learning_rate * tree.predict(X_arr)
            yield preds.copy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous targets for samples in ``X``."""
        self._check_is_fitted()
        X_arr = _validate_X(X, expected_features=self._n_features)
        assert self.init_prediction_ is not None

        preds = np.full(X_arr.shape[0], self.init_prediction_, dtype=float)
        for tree in self.estimators_:
            preds += self.learning_rate * tree.predict(X_arr)
        return preds

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return coefficient of determination (R^2) on ``(X, y)``."""
        preds = self.predict(X)
        y_arr = _validate_y_regression(y, preds.shape[0])
        ss_res = float(np.sum((y_arr - preds) ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        if ss_tot == 0.0:
            return 1.0 if ss_res == 0.0 else 0.0
        return float(1.0 - ss_res / ss_tot)


# Alias matching the lecture notebook naming convention
SquaredErrorGradientBoostingRegressor = GradientBoostingRegressor


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid activation."""
    clipped = np.clip(logits, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


class GradientBoostingClassifier:
    """Gradient Boosting classifier using log-loss (binary & multiclass).

    For binary classification (K = 2), optimizes binary cross-entropy
    L(y, F) = log(1 + exp(F)) - y * F by fitting each shallow regression tree
    to the probability residuals r_im = y_i - sigmoid(F_{m-1}(x_i)) and setting
    each leaf value via one regularized Newton-Raphson step:
        gamma = sum(r_i) / (sum(p_i * (1 - p_i)) + l2_regularization).

    For multiclass classification (K > 2), optimizes multinomial cross-entropy
    by fitting K trees per stage to one-hot probability residuals y_ik - p_ik.

    Parameters
    ----------
    n_estimators : int, default=100
        Maximum number of boosting stages.
    learning_rate : float, default=0.1
        Shrinkage factor nu in (0, 1].
    max_depth : int, default=3
        Maximum depth of each weak regression tree.
    min_samples_split : int, default=2
        Minimum number of samples required to split an internal node.
    min_samples_leaf : int, default=1
        Minimum number of samples required in each leaf node.
    l2_regularization : float, default=1e-6
        L2 denominator stabilizer in Newton-Raphson leaf updates.
    subsample : float, default=1.0
        Fraction of training samples drawn without replacement per stage.
    validation_fraction : float or None, default=None
        Optional fraction of training rows held out inside the training boundary
        to track validation log-loss and support early stopping.
    n_iter_no_change : int or None, default=None
        Early stopping patience on validation log-loss. None disables early
        stopping.
    tol : float, default=1e-4
        Minimum validation log-loss decrease required to reset patience.
    random_state : int or None, default=None
        Optional random seed for reproducibility.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        l2_regularization: float = 1e-6,
        subsample: float = 1.0,
        validation_fraction: float | None = None,
        n_iter_no_change: int | None = None,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators: int = _validate_int_param(
            n_estimators, "n_estimators", min_value=1
        )  # type: ignore[assignment]
        self.learning_rate: float = _validate_float_param(
            learning_rate,
            "learning_rate",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
        )  # type: ignore[assignment]
        self.max_depth: int = _validate_int_param(max_depth, "max_depth", min_value=0)  # type: ignore[assignment]
        self.min_samples_split: int = _validate_int_param(
            min_samples_split, "min_samples_split", min_value=2
        )  # type: ignore[assignment]
        self.min_samples_leaf: int = _validate_int_param(
            min_samples_leaf, "min_samples_leaf", min_value=1
        )  # type: ignore[assignment]
        self.l2_regularization: float = _validate_float_param(
            l2_regularization, "l2_regularization", min_value=0.0
        )  # type: ignore[assignment]
        self.subsample: float = _validate_float_param(
            subsample,
            "subsample",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
        )  # type: ignore[assignment]
        self.validation_fraction: float | None = _validate_float_param(
            validation_fraction,
            "validation_fraction",
            min_value=0.0,
            max_value=1.0,
            strict_min=True,
            strict_max=True,
            allow_none=True,
        )
        self.n_iter_no_change: int | None = _validate_int_param(
            n_iter_no_change, "n_iter_no_change", min_value=1, allow_none=True
        )
        self.tol: float = _validate_float_param(tol, "tol", min_value=0.0)  # type: ignore[assignment]
        if random_state is not None and (
            isinstance(random_state, bool)
            or not isinstance(random_state, (int, np.integer))
        ):
            raise ValueError("random_state must be None or an integer.")
        self.random_state: int | None = (
            None if random_state is None else int(random_state)
        )

        self._classes: np.ndarray | None = None
        self.init_logits_: np.ndarray | None = None
        self.estimators_: list[list[_BoostedRegressionTree]] = []
        self.training_loss_: np.ndarray | None = None
        self.validation_loss_: np.ndarray | None = None
        self.n_estimators_: int = 0
        self.feature_importances_: np.ndarray | None = None
        self._n_features: int | None = None

    @property
    def classes_(self) -> np.ndarray | None:
        """Sorted unique class labels observed during training."""
        return None if self._classes is None else self._classes.copy()

    @staticmethod
    def _binary_log_loss(y_bin: np.ndarray, probs: np.ndarray) -> float:
        p = np.clip(probs, 1e-15, 1.0 - 1e-15)
        return float(-np.mean(y_bin * np.log(p) + (1.0 - y_bin) * np.log(1.0 - p)))

    @staticmethod
    def _multiclass_log_loss(y_idx: np.ndarray, probs: np.ndarray) -> float:
        p = np.clip(probs[np.arange(len(y_idx)), y_idx], 1e-15, 1.0)
        return float(-np.mean(np.log(p)))

    def _split_train_validation(
        self,
        X: np.ndarray,
        y_idx: np.ndarray,
        val_frac: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_samples = X.shape[0]
        n_val = max(1, round(n_samples * val_frac))
        if n_samples - n_val < 2:
            raise ValueError(
                "Not enough samples to create an internal validation split."
            )
        perm = rng.permutation(n_samples)
        val_idx, fit_idx = perm[:n_val], perm[n_val:]
        return X[fit_idx], y_idx[fit_idx], X[val_idx], y_idx[val_idx]

    def train(self, X: np.ndarray, y: np.ndarray) -> GradientBoostingClassifier:
        """Fit the gradient boosting classifier stagewise on ``(X, y)``."""
        X_arr = _validate_X(X)
        y_arr = _validate_y_classification(y, X_arr.shape[0])
        classes, y_idx = np.unique(y_arr, return_inverse=True)
        n_classes = classes.shape[0]
        if n_classes < 2:
            raise ValueError(
                "GradientBoostingClassifier requires at least 2 distinct classes."
            )

        rng = np.random.default_rng(self.random_state)
        use_val = (
            self.n_iter_no_change is not None or self.validation_fraction is not None
        )
        if use_val:
            val_frac = (
                0.1 if self.validation_fraction is None else self.validation_fraction
            )
            X_fit, y_fit, X_val, y_val = self._split_train_validation(
                X_arr, y_idx, val_frac, rng
            )
        else:
            X_fit, y_fit = X_arr, y_idx
            X_val, y_val = None, None

        n_fit, n_features = X_fit.shape
        self._n_features = n_features
        self._classes = classes
        eps = 1e-12
        reg = max(self.l2_regularization, 1e-12)
        subsample_size = max(1, round(self.subsample * n_fit))

        estimators: list[list[_BoostedRegressionTree]] = []
        train_losses: list[float] = []
        val_losses: list[float] = []

        best_val_loss = float("inf")
        best_stage = 0
        no_improve_count = 0

        if n_classes == 2:
            y_bin = y_fit.astype(float)
            p_init = float(np.clip(np.mean(y_bin), eps, 1.0 - eps))
            init_logit = float(np.log(p_init / (1.0 - p_init)))
            self.init_logits_ = np.array([init_logit], dtype=float)

            train_logits = np.full(n_fit, init_logit, dtype=float)
            val_logits = (
                np.full(X_val.shape[0], init_logit, dtype=float)
                if X_val is not None
                else None
            )

            for stage in range(1, self.n_estimators + 1):
                probs = _sigmoid(train_logits)
                residuals = y_bin - probs
                hessian = probs * (1.0 - probs)

                if self.subsample < 1.0 and subsample_size < n_fit:
                    row_idx = rng.choice(n_fit, size=subsample_size, replace=False)
                    X_stage = X_fit[row_idx]
                    r_stage = residuals[row_idx]
                    h_stage = hessian[row_idx]
                else:
                    X_stage, r_stage, h_stage = X_fit, residuals, hessian

                def _binary_leaf_value(
                    leaf_r: np.ndarray,
                    leaf_idx: np.ndarray,
                    hess: np.ndarray = h_stage,
                ) -> float:
                    return float(np.sum(leaf_r) / (np.sum(hess[leaf_idx]) + reg))

                tree = _BoostedRegressionTree(
                    max_depth=self.max_depth,
                    min_samples_split=self.min_samples_split,
                    min_samples_leaf=self.min_samples_leaf,
                )
                tree.train(X_stage, r_stage, leaf_value_fn=_binary_leaf_value)
                estimators.append([tree])

                train_logits = train_logits + self.learning_rate * tree.predict(X_fit)
                train_losses.append(
                    self._binary_log_loss(y_bin, _sigmoid(train_logits))
                )

                if X_val is not None and y_val is not None and val_logits is not None:
                    val_logits = val_logits + self.learning_rate * tree.predict(X_val)
                    val_loss = self._binary_log_loss(
                        y_val.astype(float), _sigmoid(val_logits)
                    )
                    val_losses.append(val_loss)
                    if val_loss < best_val_loss - self.tol:
                        best_val_loss = val_loss
                        best_stage = stage
                        no_improve_count = 0
                    else:
                        no_improve_count += 1
                    if (
                        self.n_iter_no_change is not None
                        and no_improve_count >= self.n_iter_no_change
                    ):
                        break
        else:
            priors = np.bincount(y_fit, minlength=n_classes).astype(float) / n_fit
            priors = np.clip(priors, eps, 1.0)
            init_logits = np.log(priors)
            init_logits -= np.mean(init_logits)
            self.init_logits_ = init_logits

            y_onehot = np.eye(n_classes, dtype=float)[y_fit]
            train_logits = np.tile(init_logits, (n_fit, 1))
            val_logits = (
                np.tile(init_logits, (X_val.shape[0], 1)) if X_val is not None else None
            )
            scale_factor = (n_classes - 1.0) / n_classes

            for stage in range(1, self.n_estimators + 1):
                probs = _softmax(train_logits)
                residuals = y_onehot - probs

                if self.subsample < 1.0 and subsample_size < n_fit:
                    row_idx = rng.choice(n_fit, size=subsample_size, replace=False)
                else:
                    row_idx = None

                stage_trees: list[_BoostedRegressionTree] = []
                for k in range(n_classes):
                    if row_idx is not None:
                        X_stage = X_fit[row_idx]
                        r_stage = residuals[row_idx, k]
                    else:
                        X_stage = X_fit
                        r_stage = residuals[:, k]

                    def _multiclass_leaf_value(
                        leaf_r: np.ndarray, _leaf_idx: np.ndarray
                    ) -> float:
                        abs_r = np.abs(leaf_r)
                        denom = float(np.sum(abs_r * (1.0 - abs_r))) + reg
                        return float(scale_factor * np.sum(leaf_r) / denom)

                    tree = _BoostedRegressionTree(
                        max_depth=self.max_depth,
                        min_samples_split=self.min_samples_split,
                        min_samples_leaf=self.min_samples_leaf,
                    )
                    tree.train(X_stage, r_stage, leaf_value_fn=_multiclass_leaf_value)
                    stage_trees.append(tree)
                    train_logits[:, k] += self.learning_rate * tree.predict(X_fit)

                estimators.append(stage_trees)
                train_losses.append(
                    self._multiclass_log_loss(y_fit, _softmax(train_logits))
                )

                if X_val is not None and y_val is not None and val_logits is not None:
                    for k, tree in enumerate(stage_trees):
                        val_logits[:, k] += self.learning_rate * tree.predict(X_val)
                    val_loss = self._multiclass_log_loss(y_val, _softmax(val_logits))
                    val_losses.append(val_loss)
                    if val_loss < best_val_loss - self.tol:
                        best_val_loss = val_loss
                        best_stage = stage
                        no_improve_count = 0
                    else:
                        no_improve_count += 1
                    if (
                        self.n_iter_no_change is not None
                        and no_improve_count >= self.n_iter_no_change
                    ):
                        break

        if self.n_iter_no_change is not None and best_stage > 0:
            estimators = estimators[:best_stage]
            train_losses = train_losses[:best_stage]
            val_losses = val_losses[:best_stage]

        self.estimators_ = estimators
        self.n_estimators_ = len(estimators)
        self.training_loss_ = np.asarray(train_losses, dtype=float)
        self.validation_loss_ = np.asarray(val_losses, dtype=float) if use_val else None

        total_gains = np.zeros(n_features, dtype=float)
        for stage_trees in self.estimators_:
            for tree in stage_trees:
                if tree.feature_gains_ is not None:
                    total_gains += tree.feature_gains_
        gain_sum = float(np.sum(total_gains))
        self.feature_importances_ = (
            total_gains / gain_sum if gain_sum > 0.0 else total_gains
        )

        return self

    def train_with_data(
        self, X: np.ndarray, y: np.ndarray
    ) -> GradientBoostingClassifier:
        """Alias for ``train`` matching the package estimator API."""
        return self.train(X, y)

    def fit(self, X: np.ndarray, y: np.ndarray) -> GradientBoostingClassifier:
        """Alias for ``train``."""
        return self.train(X, y)

    def _check_is_fitted(self) -> None:
        if (
            self._classes is None
            or self.init_logits_ is None
            or self._n_features is None
            or not self.estimators_
        ):
            raise ValueError("Model must be trained before making predictions.")

    def _logits_to_proba(self, logits: np.ndarray) -> np.ndarray:
        assert self._classes is not None
        if self._classes.shape[0] == 2:
            p1 = _sigmoid(logits[:, 0])
            return np.column_stack([1.0 - p1, p1])
        return _softmax(logits)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Return raw log-odds scores for ``X``."""
        self._check_is_fitted()
        X_arr = _validate_X(X, expected_features=self._n_features)
        assert self.init_logits_ is not None

        n_cols = self.init_logits_.shape[0]
        logits = np.tile(self.init_logits_, (X_arr.shape[0], 1))
        for stage_trees in self.estimators_:
            for k, tree in enumerate(stage_trees):
                logits[:, k] += self.learning_rate * tree.predict(X_arr)
        return logits[:, 0] if n_cols == 1 else logits

    def staged_predict_proba(self, X: np.ndarray) -> Iterator[np.ndarray]:
        """Yield predicted class probabilities after each boosting stage 1..M."""
        self._check_is_fitted()
        X_arr = _validate_X(X, expected_features=self._n_features)
        assert self.init_logits_ is not None

        logits = np.tile(self.init_logits_, (X_arr.shape[0], 1))
        for stage_trees in self.estimators_:
            for k, tree in enumerate(stage_trees):
                logits[:, k] += self.learning_rate * tree.predict(X_arr)
            yield self._logits_to_proba(logits)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities aligned with ``classes_``."""
        self._check_is_fitted()
        raw = self.decision_function(X)
        logits = raw[:, np.newaxis] if raw.ndim == 1 else raw
        return self._logits_to_proba(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for samples in ``X``."""
        probs = self.predict_proba(X)
        assert self._classes is not None
        return self._classes[np.argmax(probs, axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return classification accuracy on ``(X, y)``."""
        preds = self.predict(X)
        y_arr = _validate_y_classification(y, preds.shape[0])
        return float(np.mean(preds == y_arr))


__all__ = [
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "SquaredErrorGradientBoostingRegressor",
]
