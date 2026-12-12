"""Principal Component Analysis (PCA) implementation."""

import numpy as np


class PCA:
    """
    Principal Component Analysis (PCA) model.

    PCA reduces the dimensionality of data by projecting it onto the
    directions of maximum variance.

    Parameters
    ----------
    n_components : int, default=2
        The number of principal components to keep.

    Attributes
    ----------
    components : numpy.ndarray of shape (n_features, n_components)
        Principal axes in feature space representing the directions of maximum variance.
    mean : numpy.ndarray of shape (n_features,)
        Per-feature empirical mean estimated from the training set.
    explained_variance : numpy.ndarray of shape (n_components,)
        Amount of variance explained by each of the selected components.
    explained_variance_ratio : numpy.ndarray of shape (n_components,)
        Proportion of total variance explained by each of the selected components.
    """

    def __init__(self, n_components=2):
        if (
            isinstance(n_components, bool)
            or not isinstance(n_components, (int, np.integer))
            or n_components <= 0
        ):
            raise ValueError("n_components must be a positive integer.")

        self.n_components = int(n_components)
        self.components = None
        self.mean = None
        self.explained_variance = None
        self.explained_variance_ratio = None

    def train(self, X):
        """
        Fits the PCA model by calculating the principal components of X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.

        Returns
        -------
        self : object
            Fitted PCA estimator.
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array of shape (n_samples, n_features).")
        if X.shape[0] < 2:
            raise ValueError("X must contain at least 2 samples to compute covariance.")
        if self.n_components > X.shape[1]:
            raise ValueError(
                f"n_components ({self.n_components}) cannot exceed n_features ({X.shape[1]})."
            )

        # Center the data (zero-mean)
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean

        # Compute the covariance matrix (rowvar=False because columns are features)
        cov_matrix = np.atleast_2d(np.cov(X_centered, rowvar=False))

        # Calculate eigenvalues and eigenvectors
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        # Sort eigenvectors by eigenvalues in descending order
        idxs = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.maximum(eigenvalues[idxs], 0.0)
        eigenvectors = eigenvectors[:, idxs]

        # Calculate total variance before slicing eigenvalues
        total_variance = float(np.sum(eigenvalues))

        # Store the top n_components
        self.components = eigenvectors[:, : self.n_components]
        self.explained_variance = eigenvalues[: self.n_components]

        # Calculate and store the explained variance ratio
        if total_variance > 0.0:
            self.explained_variance_ratio = self.explained_variance / total_variance
        else:
            self.explained_variance_ratio = np.zeros(self.n_components, dtype=float)

        return self

    def fit(self, X):
        """Alias for train(X)."""
        return self.train(X)

    def transform(self, X):
        """
        Projects the data into the reduced dimensional space.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data to transform.

        Returns
        -------
        X_projected : numpy.ndarray of shape (n_samples, n_components)
            The data projected onto the principal components.
        """
        if self.components is None or self.mean is None:
            raise RuntimeError(
                "The model has not been trained yet. Call 'train' first."
            )

        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.mean.shape[0]:
            raise ValueError(
                f"X must be a 2D array with {self.mean.shape[0]} features."
            )

        # Center the data using the mean learned during training
        X_centered = X - self.mean

        # Project data: X_new = X_centered @ W
        return np.dot(X_centered, self.components)

    def fit_transform(self, X):
        """Fits the model and returns the projected data in one step."""
        return self.train(X).transform(X)
