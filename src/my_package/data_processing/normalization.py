import numpy as np


def normalize_data(X: np.ndarray) -> np.ndarray:
    """Standardize features by removing the mean and scaling to unit variance.

    Computes ``z = (X - mean) / std`` column-wise. Columns with zero standard
    deviation are scaled by ``1.0`` to avoid division by zero.

    Parameters
    ----------
    X : np.ndarray
        Two-dimensional feature matrix of shape (n_samples, n_features).

    Returns
    -------
    np.ndarray
        Standardized feature matrix of shape (n_samples, n_features).

    Raises
    ------
    ValueError
        If ``X`` is not a nonempty 2D array with at least one feature, or if
        it contains non-finite values.
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError(
            "X must be a nonempty 2D array with at least one feature."
        )
    if not np.isfinite(X_arr).all():
        raise ValueError("X must contain only finite values.")

    mean = np.mean(X_arr, axis=0)
    std = np.std(X_arr, axis=0)
    std = np.where(std == 0.0, 1.0, std)

    return (X_arr - mean) / std