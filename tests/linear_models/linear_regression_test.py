import numpy as np
import pytest

from my_package.linear_models.linear_regression import LinearRegression


def test_train_with_data_recovers_exact_linear_parameters() -> None:
    # Orthogonal zero-mean features ensure fast, exact gradient descent convergence
    X = np.array(
        [
            [-1.0, -1.0],
            [-1.0, 1.0],
            [1.0, -1.0],
            [1.0, 1.0],
        ]
    )
    true_weights = np.array([3.0, -2.0])
    true_bias = 5.0
    y = X @ true_weights + true_bias

    model = LinearRegression(epochs=250, learning_rate=0.1)
    returned = model.train_with_data(X, y)

    assert returned is model
    assert model._weights is not None
    assert model._bias is not None
    assert np.allclose(model._weights, true_weights, atol=1e-6)
    assert np.isclose(model._bias, true_bias, atol=1e-6)
    assert np.allclose(model.predict(X), y, atol=1e-6)


def test_error_history_tracks_initial_and_decreasing_loss() -> None:
    X = np.array([[-1.0], [0.0], [1.0]])
    y = np.array([1.0, 3.0, 5.0])

    model = LinearRegression(epochs=50, learning_rate=0.1)
    model.train_with_data(X, y)

    assert len(model._error_hist) == 51
    assert model._error_hist[-1] < model._error_hist[0]
    assert all(
        after <= before
        for before, after in zip(model._error_hist, model._error_hist[1:], strict=False)
    )


def test_predict_accepts_python_lists_and_returns_1d_array() -> None:
    X_train = [[-1.0], [1.0]]
    y_train = [0.0, 4.0]

    model = LinearRegression(epochs=200, learning_rate=0.1)
    model.train_with_data(X_train, y_train)
    preds = model.predict([[0.0], [2.0], [-2.0]])

    assert preds.shape == (3,)
    assert np.allclose(preds, np.array([2.0, 6.0, -2.0]), atol=1e-6)


def test_retraining_resets_history_and_parameters() -> None:
    X = np.array([[-1.0], [1.0]])

    model = LinearRegression(epochs=100, learning_rate=0.1)
    model.train_with_data(X, np.array([-2.0, 2.0]))
    model.train_with_data(X, np.array([5.0, 5.0]))

    assert len(model._error_hist) == 101
    assert model._weights is not None
    assert model._bias is not None
    assert np.allclose(model._weights, np.array([0.0]), atol=1e-4)
    assert np.isclose(model._bias, 5.0, atol=1e-4)


@pytest.mark.parametrize(
    ("epochs", "learning_rate"),
    [
        (0, 0.01),
        (-10, 0.01),
        (2.5, 0.01),
        (True, 0.01),
        (100, 0.0),
        (100, -0.05),
        (100, np.nan),
        (100, np.inf),
    ],
)
def test_init_rejects_invalid_hyperparameters(
    epochs: object, learning_rate: float
) -> None:
    with pytest.raises(ValueError):
        LinearRegression(epochs=epochs, learning_rate=learning_rate)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("X", "y"),
    [
        (np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])),  # 1D X
        (np.array([[1.0], [2.0]]), np.array([[1.0], [2.0]])),  # 2D y
        (np.array([[1.0], [2.0]]), np.array([1.0])),  # row mismatch
        (np.empty((0, 2)), np.empty((0,))),  # 0 samples
        (np.empty((2, 0)), np.array([1.0, 2.0])),  # 0 features
        (np.array([[1.0], [np.nan]]), np.array([1.0, 2.0])),  # NaN in X
        (np.array([[1.0], [2.0]]), np.array([1.0, np.inf])),  # inf in y
    ],
)
def test_train_with_data_rejects_invalid_inputs(X: np.ndarray, y: np.ndarray) -> None:
    model = LinearRegression()
    with pytest.raises(ValueError):
        model.train_with_data(X, y)


def test_predict_before_training_raises_value_error() -> None:
    model = LinearRegression()
    with pytest.raises(ValueError, match="trained"):
        model.predict(np.array([[1.0, 2.0]]))


@pytest.mark.parametrize(
    "X_bad",
    [
        np.array([1.0, 2.0]),  # 1D instead of 2D
        np.empty((0, 2)),  # 0 samples
        np.array([[1.0, 2.0, 3.0]]),  # wrong feature count
        np.array([[1.0, np.nan]]),  # NaN
        np.array([[1.0, np.inf]]),  # inf
    ],
)
def test_predict_rejects_invalid_inputs(X_bad: np.ndarray) -> None:
    X_train = np.array([[-1.0, -1.0], [1.0, 1.0]])
    y_train = np.array([0.0, 2.0])

    model = LinearRegression(epochs=10, learning_rate=0.1).train_with_data(
        X_train, y_train
    )
    with pytest.raises(ValueError):
        model.predict(X_bad)
