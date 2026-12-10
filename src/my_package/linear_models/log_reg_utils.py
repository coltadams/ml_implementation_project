"""Validation, RNG, and numerically stable math utilities for binary classification."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


class NotFittedError(ValueError):
    """Exception raised when an estimator method is called before fitting."""


def check_is_fitted(
    estimator: Any, attributes: tuple[str, ...] = ("is_fitted_",)
) -> None:
    """Verify that an estimator has been fitted before inference.

    Parameters
    ----------
    estimator : object
        Estimator instance to check.
    attributes : tuple of str, default=("is_fitted_",)
        Fitted attribute names that must exist and be truthy or non-None.

    Raises
    ------
    NotFittedError
        If the estimator has not been fitted yet.
    """
    is_fitted_flag = getattr(estimator, "is_fitted_", False)
    has_attrs = all(
        hasattr(estimator, attr) and getattr(estimator, attr) is not None
        for attr in attributes
    )
    if not (is_fitted_flag and has_attrs):
        cls_name = type(estimator).__name__
        raise NotFittedError(
            f"This {cls_name} instance is not fitted yet. "
            "Call 'fit' with appropriate arguments before using this estimator."
        )


def validate_random_state(
    random_state: int | np.random.Generator | None,
) -> np.random.Generator:
    """Create or pass through a NumPy random number generator.

    Parameters
    ----------
    random_state : int, np.random.Generator, or None
        Seed or existing generator for reproducible randomness.

    Returns
    -------
    np.random.Generator
        Initialized random number generator.

    Raises
    ------
    TypeError
        If ``random_state`` is not an int, ``np.random.Generator``, or ``None``.
    """
    if random_state is None:
        return np.random.default_rng()
    if isinstance(random_state, np.random.Generator):
        return random_state
    if isinstance(random_state, (int, np.integer)) and not isinstance(
        random_state, bool
    ):
        return np.random.default_rng(int(random_state))
    raise TypeError(
        "random_state must be None, an integer, or a numpy.random.Generator; "
        f"got {type(random_state).__name__}."
    )


def validate_features(
    X: ArrayLike,
    *,
    expected_n_features: int | None = None,
) -> NDArray[np.float64]:
    """Validate and convert a 2D feature matrix to float64.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Input feature matrix.
    expected_n_features : int or None, default=None
        If provided, verifies that ``X.shape[1] == expected_n_features``.

    Returns
    -------
    ndarray of shape (n_samples, n_features), dtype=float64
        Validated 2D feature array.

    Raises
    ------
    TypeError
        If ``X`` cannot be converted to a numeric floating-point array.
    ValueError
        If ``X`` is not 2D, is empty, contains NaN/Inf, or has the wrong number
        of features.
    """
    try:
        X_arr = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "X must contain numeric values convertible to float64."
        ) from exc

    if X_arr.ndim != 2:
        raise ValueError(
            f"Expected a 2D array for X with shape (n_samples, n_features), "
            f"got {X_arr.ndim}D array with shape {X_arr.shape}."
        )
    if X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError(
            f"X must be non-empty along both axes; got shape {X_arr.shape}."
        )
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X contains NaN or infinite values.")
    if expected_n_features is not None and X_arr.shape[1] != expected_n_features:
        raise ValueError(
            f"X has {X_arr.shape[1]} features, but model expects "
            f"{expected_n_features} features."
        )
    return X_arr


def validate_binary_targets(
    y: ArrayLike,
    n_samples: int,
) -> tuple[NDArray[np.float64], NDArray[Any]]:
    """Validate 1D binary target labels and encode them as {0.0, 1.0}.

    Parameters
    ----------
    y : array-like of shape (n_samples,)
        Binary target vector containing exactly two unique classes.
    n_samples : int
        Expected number of samples matching ``X.shape[0]``.

    Returns
    -------
    y_binary : ndarray of shape (n_samples,), dtype=float64
        Encoded binary targets in ``{0.0, 1.0}``.
    classes : ndarray of shape (2,)
        Sorted unique class labels corresponding to ``[0, 1]``.

    Raises
    ------
    ValueError
        If ``y`` is not 1D, mismatches ``n_samples``, contains missing/non-finite
        values, or does not have exactly two distinct classes.
    """
    y_arr = np.asarray(y)
    if y_arr.ndim != 1:
        raise ValueError(
            f"Expected a 1D array for y with shape (n_samples,), "
            f"got {y_arr.ndim}D array with shape {y_arr.shape}."
        )
    if y_arr.shape[0] != n_samples:
        raise ValueError(
            f"Inconsistent sample counts: X has {n_samples} samples, "
            f"but y has {y_arr.shape[0]} samples."
        )
    if np.issubdtype(y_arr.dtype, np.number):
        if not np.all(np.isfinite(y_arr)):
            raise ValueError("y contains NaN or infinite values.")
    elif any(val is None for val in y_arr):
        raise ValueError("y contains None values.")

    classes = np.unique(y_arr)
    if classes.size != 2:
        raise ValueError(
            f"Binary logistic regression requires exactly 2 unique classes in y; "
            f"found {classes.size} ({classes.tolist()})."
        )

    y_binary = (y_arr == classes[1]).astype(np.float64)
    return y_binary, classes


def sigmoid(z: ArrayLike) -> NDArray[np.float64]:
    """Compute the logistic sigmoid function in a numerically stable way.

    Parameters
    ----------
    z : array-like
        Input logits (real numbers).

    Returns
    -------
    ndarray of dtype float64
        Element-wise sigmoid values in the interval ``[0.0, 1.0]``.

    Notes
    -----
    Evaluates ``1 / (1 + exp(-z))`` for ``z >= 0`` and ``exp(z) / (1 + exp(z))``
    for ``z < 0`` to prevent floating-point overflow in ``np.exp``.
    """
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    pos_mask = z_arr >= 0.0
    neg_mask = ~pos_mask

    out[pos_mask] = 1.0 / (1.0 + np.exp(-z_arr[pos_mask]))
    exp_z = np.exp(z_arr[neg_mask])
    out[neg_mask] = exp_z / (1.0 + exp_z)
    return out


def binary_cross_entropy_with_logits(
    y_true: NDArray[np.float64],
    logits: NDArray[np.float64],
) -> float:
    """Compute mean binary cross-entropy directly from raw logits.

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        Binary ground-truth labels in ``{0.0, 1.0}``.
    logits : ndarray of shape (n_samples,)
        Linear scores ``z = X @ w + b``.

    Returns
    -------
    float
        Mean binary cross-entropy loss.

    Notes
    -----
    Uses the exact identity:

    .. math::
        \\ell(y, z) = \\max(z, 0) - z y + \\log(1 + e^{-|z|})

    which avoids ``log(0)`` and overflow without probability clipping.
    """
    losses = (
        np.maximum(logits, 0.0) - logits * y_true + np.log1p(np.exp(-np.abs(logits)))
    )
    return float(np.mean(losses))


def binary_cross_entropy(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    eps: float = 1e-15,
) -> float:
    """Compute mean binary cross-entropy from predicted class-1 probabilities.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Binary ground-truth labels in ``{0, 1}``.
    y_prob : array-like of shape (n_samples,)
        Predicted probabilities for the positive class in ``[0, 1]``.
    eps : float, default=1e-15
        Clipping tolerance used to prevent ``log(0)``.

    Returns
    -------
    float
        Mean binary cross-entropy loss.
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y_t * np.log(y_p) + (1.0 - y_t) * np.log(1.0 - y_p)))


def accuracy_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute classification accuracy.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground-truth labels.
    y_pred : array-like of shape (n_samples,)
        Predicted labels.

    Returns
    -------
    float
        Fraction of correctly classified samples in ``[0.0, 1.0]``.

    Raises
    ------
    ValueError
        If ``y_true`` and ``y_pred`` have different shapes or are empty.
    """
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    if y_t.shape != y_p.shape or y_t.size == 0:
        raise ValueError(
            f"y_true and y_pred must be non-empty with identical shapes; "
            f"got {y_t.shape} and {y_p.shape}."
        )
    return float(np.mean(y_t == y_p))
