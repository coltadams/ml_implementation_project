"""Binary Logistic Regression trained with gradient descent."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .log_reg_utils import (
    accuracy_score,
    binary_cross_entropy_with_logits,
    check_is_fitted,
    sigmoid,
    validate_binary_targets,
    validate_features,
    validate_random_state,
)


class LogisticRegression:
    """Binary Logistic Regression classifier using batch or mini-batch gradient descent.

    Parameters
    ----------
    learning_rate : float, default=0.01
        Step size for gradient descent updates. Must be strictly positive.
    max_iter : int, default=1000
        Maximum number of training epochs (passes over the dataset). Must be >= 1.
    l2_reg : float, default=0.0
        L2 regularization strength :math:`\\lambda \\ge 0` applied to weights
        (the intercept is not regularized).
    tol : float, default=1e-6
        Convergence tolerance on the absolute change in objective value between
        consecutive epochs. Set to ``0.0`` to disable early stopping.
    batch_size : int or None, default=None
        Mini-batch size for stochastic gradient descent. If ``None``, performs
        full-batch gradient descent.
    fit_intercept : bool, default=True
        Whether to learn an additive bias term :math:`b`.
    init : {'zeros', 'random'}, default='zeros'
        Weight initialization strategy. ``'random'`` draws from
        :math:`\\mathcal{N}(0, 0.01^2)` using ``random_state``.
    threshold : float, default=0.5
        Probability decision threshold for assigning the positive class in
        :meth:`predict`. Must be in the open interval ``(0, 1)``.
    random_state : int, np.random.Generator, or None, default=None
        Controls reproducible random weight initialization and mini-batch shuffling.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,) or None
        Learned weight vector :math:`w` after fitting.
    intercept_ : float or None
        Learned scalar bias :math:`b` after fitting (``0.0`` when
        ``fit_intercept=False``).
    classes_ : ndarray of shape (2,) or None
        Sorted unique target classes observed during :meth:`fit`.
    n_features_in_ : int or None
        Number of input features seen during :meth:`fit`.
    loss_history_ : list of float
        Regularized objective value evaluated on the full training set after
        each epoch.
    n_iter_ : int
        Number of epochs actually executed during :meth:`fit`.
    is_fitted_ : bool
        Explicit indicator of whether the model has been fitted.

    Notes
    -----
    Given features :math:`X \\in \\mathbb{R}^{n \\times d}` and encoded binary
    targets :math:`y \\in \\{0, 1\\}^n`, the model computes logits
    :math:`z = Xw + b` and probabilities :math:`\\hat{p} = \\sigma(z)` to
    minimize the L2-regularized mean binary cross-entropy objective:

    .. math::
        J(w, b) = -\\frac{1}{n} \\sum_{i=1}^{n}
        \\left[ y_i \\log(\\hat{p}_i) + (1 - y_i) \\log(1 - \\hat{p}_i) \\right]
        + \\frac{\\lambda}{2} \\|w\\|_2^2

    For a batch :math:`B` of size :math:`m`, the exact gradients are:

    .. math::
        \\nabla_w J_B = \\frac{1}{m} X_B^\\top (\\hat{p}_B - y_B) + \\lambda w,
        \\qquad
        \\nabla_b J_B = \\frac{1}{m} \\sum_{i \\in B} (\\hat{p}_i - y_i)
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        max_iter: int = 1000,
        l2_reg: float = 0.0,
        tol: float = 1e-6,
        batch_size: int | None = None,
        fit_intercept: bool = True,
        init: Literal["zeros", "random"] = "zeros",
        threshold: float = 0.5,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self._validate_hyperparameters(
            learning_rate=learning_rate,
            max_iter=max_iter,
            l2_reg=l2_reg,
            tol=tol,
            batch_size=batch_size,
            fit_intercept=fit_intercept,
            init=init,
            threshold=threshold,
            random_state=random_state,
        )

        self.learning_rate: float = float(learning_rate)
        self.max_iter: int = int(max_iter)
        self.l2_reg: float = float(l2_reg)
        self.tol: float = float(tol)
        self.batch_size: int | None = None if batch_size is None else int(batch_size)
        self.fit_intercept: bool = fit_intercept
        self.init: Literal["zeros", "random"] = init
        self.threshold: float = float(threshold)
        self.random_state: int | np.random.Generator | None = random_state

        # Explicit fitted state (populated by `fit`)
        self.coef_: NDArray[np.float64] | None = None
        self.intercept_: float | None = None
        self.classes_: NDArray[Any] | None = None
        self.n_features_in_: int | None = None
        self.loss_history_: list[float] = []
        self.n_iter_: int = 0
        self.is_fitted_: bool = False

    @staticmethod
    def _validate_hyperparameters(
        *,
        learning_rate: float,
        max_iter: int,
        l2_reg: float,
        tol: float,
        batch_size: int | None,
        fit_intercept: bool,
        init: str,
        threshold: float,
        random_state: int | np.random.Generator | None,
    ) -> None:
        """Validate constructor arguments and raise informative exceptions."""
        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float, np.floating, np.integer))
            or not np.isfinite(learning_rate)
            or learning_rate <= 0.0
        ):
            raise ValueError(
                f"learning_rate must be a finite number > 0; got {learning_rate!r}."
            )

        if (
            isinstance(max_iter, bool)
            or not isinstance(max_iter, (int, np.integer))
            or max_iter < 1
        ):
            raise ValueError(f"max_iter must be an integer >= 1; got {max_iter!r}.")

        if (
            isinstance(l2_reg, bool)
            or not isinstance(l2_reg, (int, float, np.floating, np.integer))
            or not np.isfinite(l2_reg)
            or l2_reg < 0.0
        ):
            raise ValueError(f"l2_reg must be a finite number >= 0; got {l2_reg!r}.")

        if (
            isinstance(tol, bool)
            or not isinstance(tol, (int, float, np.floating, np.integer))
            or not np.isfinite(tol)
            or tol < 0.0
        ):
            raise ValueError(f"tol must be a finite number >= 0; got {tol!r}.")

        if batch_size is not None and (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, (int, np.integer))
            or batch_size < 1
        ):
            raise ValueError(
                f"batch_size must be None or an integer >= 1; got {batch_size!r}."
            )

        if not isinstance(fit_intercept, bool):
            raise TypeError(
                f"fit_intercept must be a bool; got {type(fit_intercept).__name__}."
            )

        if init not in ("zeros", "random"):
            raise ValueError(f"init must be 'zeros' or 'random'; got {init!r}.")

        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float, np.floating, np.integer))
            or not np.isfinite(threshold)
            or not (0.0 < threshold < 1.0)
        ):
            raise ValueError(
                f"threshold must be strictly between 0 and 1; got {threshold!r}."
            )

        # Validate random_state type immediately so errors fail fast
        validate_random_state(random_state)

    def _compute_objective(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.float64],
        weights: NDArray[np.float64],
        bias: float,
    ) -> float:
        """Compute L2-regularized mean binary cross-entropy on (X, y)."""
        logits = X @ weights + bias
        bce = binary_cross_entropy_with_logits(y, logits)
        reg_penalty = 0.5 * self.l2_reg * float(np.dot(weights, weights))
        return bce + reg_penalty

    def fit(self, X: ArrayLike, y: ArrayLike) -> LogisticRegression:
        """Fit the logistic regression model on training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training feature matrix.
        y : array-like of shape (n_samples,)
            Binary target labels containing exactly two unique classes.

        Returns
        -------
        self : LogisticRegression
            Fitted estimator instance.

        Raises
        ------
        TypeError
            If ``X`` contains non-numeric values.
        ValueError
            If ``X`` or ``y`` have invalid shapes, non-finite values, mismatched
            sample counts, or do not contain exactly two classes.
        """
        X_arr = validate_features(X)
        n_samples, n_features = X_arr.shape
        y_bin, classes = validate_binary_targets(y, n_samples=n_samples)

        rng = validate_random_state(self.random_state)

        if self.init == "zeros":
            weights = np.zeros(n_features, dtype=np.float64)
        else:
            weights = rng.normal(loc=0.0, scale=0.01, size=n_features)
        bias = 0.0

        effective_batch = (
            n_samples if self.batch_size is None else min(self.batch_size, n_samples)
        )
        use_minibatch = effective_batch < n_samples

        loss_history: list[float] = []
        n_iter = 0

        for epoch in range(1, self.max_iter + 1):
            if use_minibatch:
                indices = rng.permutation(n_samples)
                for start in range(0, n_samples, effective_batch):
                    batch_idx = indices[start : start + effective_batch]
                    X_batch = X_arr[batch_idx]
                    y_batch = y_bin[batch_idx]
                    m = X_batch.shape[0]

                    logits = X_batch @ weights + bias
                    errors = sigmoid(logits) - y_batch

                    grad_w = (X_batch.T @ errors) / m + self.l2_reg * weights
                    weights -= self.learning_rate * grad_w
                    if self.fit_intercept:
                        grad_b = float(np.mean(errors))
                        bias -= self.learning_rate * grad_b
            else:
                logits = X_arr @ weights + bias
                errors = sigmoid(logits) - y_bin

                grad_w = (X_arr.T @ errors) / n_samples + self.l2_reg * weights
                weights -= self.learning_rate * grad_w
                if self.fit_intercept:
                    grad_b = float(np.mean(errors))
                    bias -= self.learning_rate * grad_b

            current_loss = self._compute_objective(X_arr, y_bin, weights, bias)
            loss_history.append(current_loss)
            n_iter = epoch

            if (
                self.tol > 0.0
                and epoch > 1
                and abs(loss_history[-2] - current_loss) < self.tol
            ):
                break

        # Store fitted state explicitly and atomically
        self.coef_ = weights
        self.intercept_ = float(bias)
        self.classes_ = classes
        self.n_features_in_ = n_features
        self.loss_history_ = loss_history
        self.n_iter_ = n_iter
        self.is_fitted_ = True
        return self

    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]:
        """Compute raw linear scores (log-odds) for input samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input feature matrix.

        Returns
        -------
        ndarray of shape (n_samples,), dtype=float64
            Linear scores :math:`z = Xw + b`.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        ValueError
            If ``X`` is invalid or its feature count does not match training data.
        """
        check_is_fitted(self, ("coef_", "intercept_", "classes_", "n_features_in_"))
        assert self.coef_ is not None and self.intercept_ is not None
        X_arr = validate_features(X, expected_n_features=self.n_features_in_)
        return X_arr @ self.coef_ + self.intercept_

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Estimate class probabilities for samples in ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input feature matrix.

        Returns
        -------
        ndarray of shape (n_samples, 2), dtype=float64
            Probability estimates ordered according to ``self.classes_``,
            where column 0 is :math:`P(y = \\text{classes\\_}[0])` and
            column 1 is :math:`P(y = \\text{classes\\_}[1])`.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        ValueError
            If ``X`` is invalid or its feature count does not match training data.
        """
        logits = self.decision_function(X)
        prob_pos = sigmoid(logits)
        prob_neg = 1.0 - prob_pos
        return np.column_stack((prob_neg, prob_pos))

    def predict(self, X: ArrayLike) -> NDArray[Any]:
        """Predict class labels for samples in ``X``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input feature matrix.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted class labels drawn from ``self.classes_``.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        ValueError
            If ``X`` is invalid or its feature count does not match training data.
        """
        probabilities = self.predict_proba(X)
        assert self.classes_ is not None
        return np.where(
            probabilities[:, 1] >= self.threshold,
            self.classes_[1],
            self.classes_[0],
        )

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Compute mean classification accuracy on the given test data and labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test feature matrix.
        y : array-like of shape (n_samples,)
            True labels for ``X``.

        Returns
        -------
        float
            Classification accuracy in ``[0.0, 1.0]``.

        Raises
        ------
        NotFittedError
            If called before :meth:`fit`.
        ValueError
            If ``X`` or ``y`` are invalid or have mismatched sample counts.
        """
        y_arr = np.asarray(y)
        if y_arr.ndim != 1:
            raise ValueError(f"Expected 1D array for y; got {y_arr.ndim}D.")
        preds = self.predict(X)
        if y_arr.shape[0] != preds.shape[0]:
            raise ValueError(
                f"Inconsistent sample counts: X has {preds.shape[0]} samples, "
                f"but y has {y_arr.shape[0]} samples."
            )
        return accuracy_score(y_arr, preds)
