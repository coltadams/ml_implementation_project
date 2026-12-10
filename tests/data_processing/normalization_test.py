import numpy as np
import pytest

from my_package.data_processing.normalization import normalize_data


def test_normalize_data_exact_values() -> None:
    X = np.array([[0.0, 10.0], [2.0, 30.0]])
    expected = np.array([[-1.0, -1.0], [1.0, 1.0]])

    scaled = normalize_data(X)

    assert scaled.shape == X.shape
    assert scaled.dtype == np.float64
    assert np.allclose(scaled, expected, atol=1e-12)


def test_normalize_data_zero_mean_and_unit_std_across_scales() -> None:
    X = np.array(
        [
            [0.0, 152.0, -4.5],
            [45.0, 161.0, -1.0],
            [90.0, 168.0, 2.5],
            [135.0, 175.0, 8.0],
        ]
    )

    scaled = normalize_data(X)

    assert scaled.shape == X.shape
    assert np.allclose(scaled.mean(axis=0), np.zeros(3), atol=1e-12)
    assert np.allclose(scaled.std(axis=0), np.ones(3), atol=1e-12)


def test_normalize_data_single_feature_column() -> None:
    X = np.array([[10.0], [20.0], [30.0]])

    scaled = normalize_data(X)

    assert scaled.shape == (3, 1)
    assert np.allclose(scaled.mean(axis=0), np.array([0.0]), atol=1e-12)
    assert np.allclose(scaled.std(axis=0), np.array([1.0]), atol=1e-12)


def test_normalize_data_handles_constant_columns_without_nan() -> None:
    X = np.array(
        [
            [5.0, 10.0, -3.0],
            [5.0, 20.0, -3.0],
            [5.0, 30.0, -3.0],
        ]
    )

    scaled = normalize_data(X)

    assert np.isfinite(scaled).all()
    assert np.allclose(scaled[:, 0], np.zeros(3), atol=1e-12)
    assert np.allclose(scaled[:, 2], np.zeros(3), atol=1e-12)
    assert np.isclose(scaled[:, 1].mean(), 0.0, atol=1e-12)
    assert np.isclose(scaled[:, 1].std(), 1.0, atol=1e-12)


def test_normalize_data_single_row_returns_zeros() -> None:
    X = np.array([[42.0, -7.5, 0.0]])

    scaled = normalize_data(X)

    assert scaled.shape == (1, 3)
    assert np.allclose(scaled, np.zeros((1, 3)), atol=1e-12)


def test_normalize_data_accepts_python_lists_and_integers() -> None:
    X = [[1, 100], [3, 200], [5, 300]]

    scaled = normalize_data(X)  # type: ignore[arg-type]

    assert isinstance(scaled, np.ndarray)
    assert scaled.dtype == np.float64
    assert np.allclose(scaled.mean(axis=0), np.zeros(2), atol=1e-12)
    assert np.allclose(scaled.std(axis=0), np.ones(2), atol=1e-12)


def test_normalize_data_does_not_mutate_input() -> None:
    X = np.array([[1.0, 100.0], [2.0, 200.0], [3.0, 300.0]])
    original = X.copy()

    _ = normalize_data(X)

    assert np.array_equal(X, original)


@pytest.mark.parametrize(
    "X_bad",
    [
        np.array(5.0),  # 0D scalar
        np.array([1.0, 2.0, 3.0]),  # 1D array
        np.ones((2, 2, 2)),  # 3D array
        np.empty((0, 2)),  # 0 samples
        np.empty((2, 0)),  # 0 features
        np.array([[1.0, np.nan], [2.0, 3.0]]),  # NaN
        np.array([[1.0, np.inf], [2.0, 3.0]]),  # +inf
        np.array([[1.0, -np.inf], [2.0, 3.0]]),  # -inf
    ],
)
def test_normalize_data_rejects_invalid_inputs(X_bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        normalize_data(X_bad)
