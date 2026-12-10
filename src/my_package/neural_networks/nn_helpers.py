"""Helper utilities for input validation, activations, losses, and initialization."""

from __future__ import annotations

import numpy as np

SUPPORTED_ACTIVATIONS = ("relu", "tanh", "sigmoid")
SUPPORTED_TASKS = ("binary", "multiclass", "regression")


def validate_positive_int(value: object, name: str) -> int:
    """Validate that a hyperparameter is a strictly positive integer."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or int(value) <= 0
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def validate_positive_float(value: object, name: str) -> float:
    """Validate that a hyperparameter is a strictly positive finite float."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.number))
        or not np.isfinite(value)
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def validate_non_negative_float(value: object, name: str) -> float:
    """Validate that a hyperparameter is a non-negative finite float."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.number))
        or not np.isfinite(value)
        or float(value) < 0.0
    ):
        raise ValueError(f"{name} must be a non-negative finite number")
    return float(value)


def validate_open_unit_interval(value: object, name: str) -> float:
    """Validate that a probability threshold lies strictly in (0, 1)."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.number))
        or not np.isfinite(value)
        or not (0.0 < float(value) < 1.0)
    ):
        raise ValueError(f"{name} must be a finite number strictly between 0 and 1")
    return float(value)


def validate_hidden_layers(hidden_layers: object) -> tuple[int, ...]:
    """Validate hidden layer width specification as a tuple of positive integers."""
    if isinstance(hidden_layers, (str, bytes)) or not isinstance(
        hidden_layers, (tuple, list)
    ):
        raise TypeError("hidden_layers must be a tuple or list of positive integers")
    validated: list[int] = []
    for width in hidden_layers:
        if (
            isinstance(width, bool)
            or not isinstance(width, (int, np.integer))
            or int(width) <= 0
        ):
            raise ValueError("Each entry in hidden_layers must be a positive integer")
        validated.append(int(width))
    return tuple(validated)


def validate_feature_matrix(
    X: object, expected_features: int | None = None
) -> np.ndarray:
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


def validate_targets(
    y: object, n_samples: int, task: str
) -> tuple[np.ndarray, np.ndarray | None]:
    """Validate 1D targets y and encode them for the requested learning task.

    Parameters
    ----------
    y : array-like
        Target values of shape (n_samples,).
    n_samples : int
        Expected number of rows matching X.
    task : {'binary', 'multiclass', 'regression'}
        Learning task type.

    Returns
    -------
    y_encoded : np.ndarray
        Target matrix of shape (n_samples, 1) for binary/regression or
        one-hot matrix of shape (n_samples, n_classes) for multiclass.
    classes : np.ndarray or None
        Sorted unique class labels for classification tasks, or None for regression.
    """
    y_arr = np.asarray(y)
    if y_arr.ndim != 1 or y_arr.shape[0] != n_samples:
        raise ValueError("X must be 2D and have the same number of rows as 1D y")
    if y_arr.shape[0] == 0:
        raise ValueError("y must be nonempty")

    if task == "regression":
        try:
            y_float = np.asarray(y_arr, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Regression targets y must be numeric") from exc
        if not np.isfinite(y_float).all():
            raise ValueError("y must contain only finite values")
        return y_float.reshape(-1, 1), None

    # Check for NaN/None in object or float classification labels
    if y_arr.dtype.kind in {"f", "c"} and not np.isfinite(y_arr).all():
        raise ValueError("y must contain only finite values")
    if y_arr.dtype == object and any(
        val is None or (isinstance(val, float) and np.isnan(val)) for val in y_arr
    ):
        raise ValueError("y must not contain None or NaN values")

    classes = np.unique(y_arr)
    if task == "binary":
        if classes.shape[0] != 2:
            raise ValueError(
                f"Binary classification requires exactly 2 unique classes, got {classes.shape[0]}"
            )
        y_binary = (y_arr == classes[1]).astype(float).reshape(-1, 1)
        return y_binary, classes

    if task == "multiclass":
        if classes.shape[0] < 2:
            raise ValueError(
                f"Multiclass classification requires at least 2 unique classes, got {classes.shape[0]}"
            )
        class_indices = np.searchsorted(classes, y_arr)
        y_onehot = np.eye(classes.shape[0], dtype=float)[class_indices]
        return y_onehot, classes

    raise ValueError(f"Unsupported task '{task}'. Choose from {SUPPORTED_TASKS}.")


def relu(z: np.ndarray) -> np.ndarray:
    """Compute elementwise ReLU activation."""
    return np.maximum(0.0, z)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    """Compute derivative of ReLU with respect to pre-activation z."""
    return (z > 0.0).astype(float)


def tanh(z: np.ndarray) -> np.ndarray:
    """Compute elementwise hyperbolic tangent activation."""
    return np.tanh(z)


def tanh_derivative(z: np.ndarray) -> np.ndarray:
    """Compute derivative of tanh with respect to pre-activation z."""
    a = np.tanh(z)
    return 1.0 - a**2


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Compute numerically stable elementwise logistic sigmoid."""
    z_clipped = np.clip(z, -500.0, 500.0)
    return np.where(
        z_clipped >= 0.0,
        1.0 / (1.0 + np.exp(-z_clipped)),
        np.exp(z_clipped) / (1.0 + np.exp(z_clipped)),
    )


def sigmoid_derivative(z: np.ndarray) -> np.ndarray:
    """Compute derivative of sigmoid with respect to pre-activation z."""
    s = sigmoid(z)
    return s * (1.0 - s)


def softmax(z: np.ndarray) -> np.ndarray:
    """Compute numerically stable row-wise softmax probabilities."""
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def get_activation(name: str):
    """Return (activation_fn, derivative_fn) for a supported hidden activation."""
    if name == "relu":
        return relu, relu_derivative
    if name == "tanh":
        return tanh, tanh_derivative
    if name == "sigmoid":
        return sigmoid, sigmoid_derivative
    raise ValueError(
        f"Unsupported activation '{name}'. Choose from {SUPPORTED_ACTIVATIONS}."
    )


def half_mse_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute half mean squared error: (1 / 2n) * sum((y_pred - y_true)^2)."""
    error = y_pred - y_true
    return float(np.mean(error**2) / 2.0)


def binary_cross_entropy_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute mean binary cross-entropy loss with clipping for stability."""
    eps = 1e-12
    p = np.clip(y_prob, eps, 1.0 - eps)
    loss = -(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))
    return float(np.mean(loss))


def categorical_cross_entropy_loss(
    y_true_onehot: np.ndarray, y_prob: np.ndarray
) -> float:
    """Compute mean categorical cross-entropy loss with clipping for stability."""
    eps = 1e-12
    p = np.clip(y_prob, eps, 1.0 - eps)
    loss = -np.sum(y_true_onehot * np.log(p), axis=1)
    return float(np.mean(loss))


def initialize_layer_parameters(
    layer_dims: list[int],
    activation: str,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Initialize weight matrices and zero bias vectors for each dense layer."""
    weights: list[np.ndarray] = []
    biases: list[np.ndarray] = []
    num_transitions = len(layer_dims) - 1

    for idx in range(num_transitions):
        fan_in = layer_dims[idx]
        fan_out = layer_dims[idx + 1]
        is_hidden = idx < num_transitions - 1

        if is_hidden and activation == "relu":
            scale = np.sqrt(2.0 / fan_in)
        else:
            scale = np.sqrt(1.0 / fan_in)

        W = rng.normal(loc=0.0, scale=scale, size=(fan_in, fan_out))
        b = np.zeros((1, fan_out), dtype=float)
        weights.append(W)
        biases.append(b)

    return weights, biases
