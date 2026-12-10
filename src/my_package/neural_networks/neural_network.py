"""Neural Network implemented with NumPy."""

from __future__ import annotations

import numpy as np

try:
    from .nn_helpers import (
        SUPPORTED_ACTIVATIONS,
        SUPPORTED_TASKS,
        binary_cross_entropy_loss,
        categorical_cross_entropy_loss,
        get_activation,
        half_mse_loss,
        initialize_layer_parameters,
        sigmoid,
        softmax,
        validate_feature_matrix,
        validate_hidden_layers,
        validate_non_negative_float,
        validate_open_unit_interval,
        validate_positive_float,
        validate_positive_int,
        validate_targets,
    )
except ImportError:
    from nn_helpers import (
        SUPPORTED_ACTIVATIONS,
        SUPPORTED_TASKS,
        binary_cross_entropy_loss,
        categorical_cross_entropy_loss,
        get_activation,
        half_mse_loss,
        initialize_layer_parameters,
        sigmoid,
        softmax,
        validate_feature_matrix,
        validate_hidden_layers,
        validate_non_negative_float,
        validate_open_unit_interval,
        validate_positive_float,
        validate_positive_int,
        validate_targets,
    )


class NeuralNetwork:
    """Multi-Layer Perceptron supporting binary classification, multiclass, and regression.

    Parameters
    ----------
    hidden_layers : tuple[int, ...] | list[int], default=(16, 8)
        Number of neurons in each hidden layer. Pass an empty tuple/list ``()``
        for a zero-hidden-layer linear/logistic model.
    activation : {'relu', 'tanh', 'sigmoid'}, default='relu'
        Activation function applied after every hidden layer.
    task : {'binary', 'multiclass', 'regression'}, default='binary'
        Prediction task determining output activation and training loss:
        - ``'binary'``: sigmoid output with binary cross-entropy loss.
        - ``'multiclass'``: softmax output with categorical cross-entropy loss.
        - ``'regression'``: linear output with half-MSE loss.
    epochs : int, default=1000
        Positive number of training epochs.
    learning_rate : float, default=0.02
        Positive fixed step size for gradient descent updates.
    l2_reg : float, default=0.0
        Non-negative L2 weight decay strength applied to weight matrices.
    batch_size : int | None, default=None
        Mini-batch size for stochastic gradient descent. When ``None``, full-batch
        gradient descent is performed.
    tol : float, default=0.0
        Non-negative early-stopping tolerance on absolute epoch-over-epoch loss
        change. Set to ``0.0`` to always run all ``epochs``.
    threshold : float, default=0.5
        Probability threshold in ``(0, 1)`` used by ``predict`` when
        ``task='binary'``.
    random_state : int | None, default=42
        Random seed for reproducible weight initialization and mini-batch shuffling.
    """

    def __init__(
        self,
        hidden_layers: tuple[int, ...] | list[int] = (16, 8),
        activation: str = "relu",
        task: str = "binary",
        epochs: int = 1000,
        learning_rate: float = 0.02,
        l2_reg: float = 0.0,
        batch_size: int | None = None,
        tol: float = 0.0,
        threshold: float = 0.5,
        random_state: int | None = 42,
    ) -> None:
        self._hidden_layers = validate_hidden_layers(hidden_layers)

        if not isinstance(activation, str) or activation not in SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {SUPPORTED_ACTIVATIONS}, got {activation!r}"
            )
        if not isinstance(task, str) or task not in SUPPORTED_TASKS:
            raise ValueError(f"task must be one of {SUPPORTED_TASKS}, got {task!r}")

        self._activation = activation
        self._task = task
        self._epochs = validate_positive_int(epochs, "epochs")
        self._learning_rate = validate_positive_float(learning_rate, "learning_rate")
        self._l2_reg = validate_non_negative_float(l2_reg, "l2_reg")
        self._batch_size = (
            None
            if batch_size is None
            else validate_positive_int(batch_size, "batch_size")
        )
        self._tol = validate_non_negative_float(tol, "tol")
        self._threshold = validate_open_unit_interval(threshold, "threshold")

        if random_state is not None and (
            isinstance(random_state, bool)
            or not isinstance(random_state, (int, np.integer))
        ):
            raise ValueError("random_state must be an integer or None")
        self._random_state = None if random_state is None else int(random_state)

        self._weights: list[np.ndarray] = []
        self._biases: list[np.ndarray] = []
        self._error_hist: list[float] = []
        self._n_iter: int = 0
        self._classes: np.ndarray | None = None

    @property
    def weights(self) -> list[np.ndarray]:
        """List of learned weight matrices from input to output layer."""
        return [w.copy() for w in self._weights]

    @property
    def biases(self) -> list[np.ndarray]:
        """List of learned bias row vectors from input to output layer."""
        return [b.copy() for b in self._biases]

    @property
    def error_hist(self) -> list[float]:
        """Training loss history (initial loss followed by each completed epoch)."""
        return list(self._error_hist)

    @property
    def loss_history_(self) -> list[float]:
        """Per-epoch training loss values after each completed epoch."""
        return list(self._error_hist[1:])

    @property
    def n_iter_(self) -> int:
        """Number of training epochs completed."""
        return self._n_iter

    @property
    def classes_(self) -> np.ndarray | None:
        """Sorted unique class labels for classification tasks, or None for regression."""
        return None if self._classes is None else self._classes.copy()

    def _forward_pass(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Run forward propagation and cache linear pre-activations and activations."""
        act_fn, _ = get_activation(self._activation)
        activations: list[np.ndarray] = [X]
        pre_activations: list[np.ndarray] = []
        num_layers = len(self._weights)

        current = X
        for idx in range(num_layers):
            z = current @ self._weights[idx] + self._biases[idx]
            pre_activations.append(z)
            if idx < num_layers - 1:
                current = act_fn(z)
            else:
                if self._task == "binary":
                    current = sigmoid(z)
                elif self._task == "multiclass":
                    current = softmax(z)
                else:
                    current = z
            activations.append(current)

        return pre_activations, activations

    def _compute_loss(self, y_encoded: np.ndarray, y_out: np.ndarray) -> float:
        """Compute data loss plus optional L2 weight penalty."""
        if self._task == "binary":
            data_loss = binary_cross_entropy_loss(y_encoded, y_out)
        elif self._task == "multiclass":
            data_loss = categorical_cross_entropy_loss(y_encoded, y_out)
        else:
            data_loss = half_mse_loss(y_encoded, y_out)

        if self._l2_reg > 0.0:
            l2_penalty = (
                0.5 * self._l2_reg * sum(float(np.sum(w**2)) for w in self._weights)
            )
            return data_loss + l2_penalty
        return data_loss

    def _backward_and_update(
        self,
        pre_activations: list[np.ndarray],
        activations: list[np.ndarray],
        y_batch: np.ndarray,
    ) -> None:
        """Compute gradients via backpropagation and apply gradient descent updates."""
        _, act_deriv = get_activation(self._activation)
        batch_n = y_batch.shape[0]
        num_layers = len(self._weights)

        # For MSE + linear, BCE + sigmoid, and CCE + softmax, dL/dz_out = (y_hat - y) / n
        dz = (activations[-1] - y_batch) / batch_n

        for idx in range(num_layers - 1, -1, -1):
            a_prev = activations[idx]
            dw = a_prev.T @ dz
            if self._l2_reg > 0.0:
                dw = dw + self._l2_reg * self._weights[idx]
            db = np.sum(dz, axis=0, keepdims=True)

            if idx > 0:
                da_prev = dz @ self._weights[idx].T
                dz = da_prev * act_deriv(pre_activations[idx - 1])

            self._weights[idx] -= self._learning_rate * dw
            self._biases[idx] -= self._learning_rate * db

    def train_with_data(self, X: np.ndarray, y: np.ndarray) -> NeuralNetwork:
        """Fit network weights and biases using backpropagation and gradient descent.

        Parameters
        ----------
        X : np.ndarray
            Two-dimensional feature matrix of shape (n_samples, n_features).
        y : np.ndarray
            One-dimensional target array of shape (n_samples,).

        Returns
        -------
        NeuralNetwork
            The fitted model instance.

        Raises
        ------
        ValueError
            If X or y have invalid shapes, are empty, or contain invalid values.
        """
        X_arr = validate_feature_matrix(X)
        n_samples, n_features = X_arr.shape
        y_encoded, classes = validate_targets(y, n_samples, self._task)
        self._classes = classes

        output_dim = y_encoded.shape[1]
        layer_dims = [n_features, *self._hidden_layers, output_dim]

        rng = np.random.default_rng(self._random_state)
        self._weights, self._biases = initialize_layer_parameters(
            layer_dims, self._activation, rng
        )

        # Record initial loss before epoch 1 (matching LinearRegression._error_hist)
        _, initial_acts = self._forward_pass(X_arr)
        prev_loss = self._compute_loss(y_encoded, initial_acts[-1])
        self._error_hist = [prev_loss]
        self._n_iter = 0

        for epoch in range(1, self._epochs + 1):
            if self._batch_size is None or self._batch_size >= n_samples:
                pre_acts, acts = self._forward_pass(X_arr)
                self._backward_and_update(pre_acts, acts, y_encoded)
            else:
                perm = rng.permutation(n_samples)
                X_shuffled = X_arr[perm]
                y_shuffled = y_encoded[perm]
                for start in range(0, n_samples, self._batch_size):
                    end = start + self._batch_size
                    pre_acts, acts = self._forward_pass(X_shuffled[start:end])
                    self._backward_and_update(pre_acts, acts, y_shuffled[start:end])

            _, epoch_acts = self._forward_pass(X_arr)
            curr_loss = self._compute_loss(y_encoded, epoch_acts[-1])
            self._error_hist.append(curr_loss)
            self._n_iter = epoch

            if self._tol > 0.0 and abs(prev_loss - curr_loss) < self._tol:
                break
            prev_loss = curr_loss

        return self

    def fit(self, X: np.ndarray, y: np.ndarray) -> NeuralNetwork:
        """Alias for ``train_with_data`` matching the scikit-learn / LogisticRegression API."""
        return self.train_with_data(X, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities for classification tasks.

        Parameters
        ----------
        X : np.ndarray
            Input feature matrix of shape (n_samples, n_features).

        Returns
        -------
        np.ndarray
            Probability matrix of shape (n_samples, n_classes).

        Raises
        ------
        ValueError
            If the model is untrained, ``task='regression'``, or ``X`` is invalid.
        """
        if not self._weights:
            raise ValueError("Model must be trained before making predictions.")
        if self._task == "regression":
            raise ValueError(
                "predict_proba is only available for classification tasks."
            )

        X_arr = validate_feature_matrix(X, expected_features=self._weights[0].shape[0])
        _, activations = self._forward_pass(X_arr)
        probs = activations[-1]

        if self._task == "binary":
            p1 = probs.reshape(-1)
            return np.column_stack([1.0 - p1, p1])
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values or class labels for input samples ``X``.

        Parameters
        ----------
        X : np.ndarray
            Input feature matrix of shape (n_samples, n_features).

        Returns
        -------
        np.ndarray
            Predicted continuous values of shape (n_samples,) for regression,
            or predicted class labels of shape (n_samples,) for classification.
        """
        if not self._weights:
            raise ValueError("Model must be trained before making predictions.")

        X_arr = validate_feature_matrix(X, expected_features=self._weights[0].shape[0])
        _, activations = self._forward_pass(X_arr)
        raw_output = activations[-1]

        if self._task == "regression":
            return raw_output.reshape(-1)

        assert self._classes is not None
        if self._task == "binary":
            positive_mask = raw_output.reshape(-1) >= self._threshold
            return np.where(positive_mask, self._classes[1], self._classes[0])

        class_indices = np.argmax(raw_output, axis=1)
        return self._classes[class_indices]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return classification accuracy or regression R^2 score on ``(X, y)``."""
        y_arr = np.asarray(y)
        preds = self.predict(X)
        if y_arr.ndim != 1 or y_arr.shape[0] != preds.shape[0]:
            raise ValueError("y must be 1D with the same number of rows as X")

        if self._task == "regression":
            y_float = np.asarray(y_arr, dtype=float)
            ss_res = float(np.sum((y_float - preds) ** 2))
            ss_tot = float(np.sum((y_float - np.mean(y_float)) ** 2))
            if ss_tot == 0.0:
                return 1.0 if ss_res == 0.0 else 0.0
            return 1.0 - ss_res / ss_tot

        return float(np.mean(preds == y_arr))
