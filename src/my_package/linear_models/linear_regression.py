import numpy as np


class LinearRegression:
    def __init__(self, epochs: int = 1000, learning_rate: float = 0.02) -> None:
        """Initialize a linear regression model.

        Parameters
        epochs : int, default=250
            Positive number of full-batch gradient descent iterations.
        learning_rate : float, default=0.01
            Positive fixed step size for parameter updates.

        Raises
        ValueError
            If epochs is not a positive integer or learning_rate is not a
            positive finite number.
        """
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float, np.number))
            or not np.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError("learning_rate must be a positive finite number")

        self._epochs = epochs
        self._learning_rate = float(learning_rate)
        self._weights: np.ndarray | None = None
        self._bias: float | None = None
        self._error_hist: list[float] = []

    def train_with_data(self, X: np.ndarray, y: np.ndarray):
        """Fit weights and bias using batch gradient descent.

        Parameters:

        X : np.ndarray
            Two-dimensional feature matrix of shape (n_samples, n_features).
        y : np.ndarray
            One-dimensional continuous targets of shape (n_samples, 1).

        Returns
        Self
            The fitted model instance.

        Raises
        ValueError
            If X or y have invalid shapes, are empty, or contain non-finite values.
        """

        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)

        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X must be 2D and have the same number of rows as 1D y")
        if X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
            raise ValueError("X and y must be nonempty with at least one feature")
        if not np.isfinite(X_arr).all() or not np.isfinite(y_arr).all():
            raise ValueError("X and y must contain only finite values")

        n_samples, n_features = X_arr.shape
        self._weights = np.zeros(n_features, dtype=float)
        self._bias = 0.0

        # Compute initial predictions and half-MSE loss before epoch 1
        y_pred = X_arr @ self._weights + self._bias
        error = y_pred - y_arr
        self._error_hist = [float(np.mean(error**2) / 2.0)]

        for _ in range(self._epochs):
            # Gradients of J(w, b) = (1 / 2n) * sum((Xw + b - y)^2)
            dw = (X_arr.T @ error) / n_samples
            db = float(np.mean(error))

            self._weights -= self._learning_rate * dw
            self._bias -= self._learning_rate * db

            # Recompute once per epoch so _error_hist[-1] matches final parameters
            y_pred = X_arr @ self._weights + self._bias
            error = y_pred - y_arr
            self._error_hist.append(float(np.mean(error**2) / 2.0))

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Calculate predictions for a trained linear regression model.

        Parameters
        X : np.ndarray
            Input feature matrix of shape (n_samples, n_features).

        Returns
        np.ndarray
            Predicted target values of shape (n_samples,).

        Raises
        ValueError
            If the model is not trained, or if X has an invalid shape or
            contains non-finite values.
        """
        if self._weights is None or self._bias is None:
            raise ValueError("Model must be trained before making predictions.")

        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("X must be a nonempty 2D array.")
        if X_arr.shape[1] != self._weights.shape[0]:
            raise ValueError(
                f"Expected {self._weights.shape[0]} features, got {X_arr.shape[1]}."
            )
        if not np.isfinite(X_arr).all():
            raise ValueError("X must contain only finite values.")

        predicted_y = X_arr @ self._weights + self._bias

        return predicted_y
