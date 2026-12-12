"""k-Means clustering implementation."""

import numpy as np


class KMeans:
    """
    k-Means clustering algorithm implementation.

    Parameters
    ----------
    k : int
        The number of clusters to form as well as the number of centroids to generate.
    max_iter : int, optional (default=100)
        Maximum number of iterations of the k-means algorithm for a single run.
    random_state : int or None, optional (default=None)
        Seed for reproducible centroid initialization and empty-cluster recovery.

    Attributes
    ----------
    centers_ : numpy.ndarray
        Coordinates of cluster centers with shape (k, n_features).
    labels_ : numpy.ndarray
        Cluster label assigned to each training point with shape (n_samples,).
    """

    def __init__(self, k, max_iter=100, random_state=None):
        if not isinstance(k, (int, np.integer)) or k <= 0:
            raise ValueError("k must be a positive integer.")
        if not isinstance(max_iter, (int, np.integer)) or max_iter <= 0:
            raise ValueError("max_iter must be a positive integer.")

        self.k = int(k)
        self.max_iter = int(max_iter)
        self.random_state = random_state
        self.centers_ = None
        self.labels_ = None

    @staticmethod
    def _distance(point1, point2):
        """Compute Euclidean distance between two points."""
        return float(np.linalg.norm(point1 - point2))

    def _assign_labels(self, X, centers):
        """
        Assigns each data point to the closest cluster center.

        Parameters
        ----------
        X : numpy.ndarray
            The dataset of shape (n_samples, n_features).
        centers : numpy.ndarray
            The current cluster centers of shape (k, n_features).

        Returns
        -------
        numpy.ndarray
            Array of assigned cluster indices for each point.
        """
        labels = np.zeros(X.shape[0], dtype=int)

        for i in range(X.shape[0]):
            distances = [self._distance(X[i], center) for center in centers]
            labels[i] = int(np.argmin(distances))

        return labels

    def _update_centers(self, X, labels, rng):
        """
        Updates the cluster centers by calculating the mean of the assigned points.

        Parameters
        ----------
        X : numpy.ndarray
            The dataset of shape (n_samples, n_features).
        labels : numpy.ndarray
            The current cluster assignments for each point.
        rng : numpy.random.Generator
            Random number generator used if an empty cluster needs re-initialization.

        Returns
        -------
        numpy.ndarray
            The newly calculated cluster centers.
        """
        new_centers = np.zeros((self.k, X.shape[1]), dtype=float)

        for j in range(self.k):
            # Extract points assigned to cluster j
            cluster_points = X[labels == j]

            if len(cluster_points) > 0:
                new_centers[j] = np.mean(cluster_points, axis=0)
            else:
                # Fallback if a cluster ends up empty: re-initialize with a random point
                new_centers[j] = X[rng.integers(0, X.shape[0])]

        return new_centers

    def fit(self, X):
        """
        Compute k-means clustering.

        Parameters
        ----------
        X : array-like
            The dataset to cluster, of shape (n_samples, n_features).

        Returns
        -------
        self : object
            Fitted estimator.
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array of shape (n_samples, n_features).")
        if self.k > X.shape[0]:
            raise ValueError("k cannot be greater than the number of samples in X.")

        rng = np.random.default_rng(self.random_state)

        # Initialize centers randomly from the dataset
        random_indices = rng.choice(X.shape[0], size=self.k, replace=False)
        self.centers_ = X[random_indices].copy()

        for _ in range(self.max_iter):
            # Assign clusters based on current centers
            self.labels_ = self._assign_labels(X, self.centers_)

            # Update centers based on current assignments
            new_centers = self._update_centers(X, self.labels_, rng)

            # Check for convergence
            if np.allclose(self.centers_, new_centers):
                self.centers_ = new_centers
                break

            self.centers_ = new_centers

        # Ensure final labels match the final converged centers
        self.labels_ = self._assign_labels(X, self.centers_)
        return self

    def predict(self, X):
        """
        Predict the closest cluster each sample in X belongs to.

        Parameters
        ----------
        X : array-like
            New data to predict, of shape (n_samples, n_features).

        Returns
        -------
        numpy.ndarray
            Index of the cluster each sample belongs to.
        """
        if self.centers_ is None:
            raise RuntimeError("The model has not been fitted yet. Call 'fit' first.")

        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.centers_.shape[1]:
            raise ValueError(
                f"X must be a 2D array with {self.centers_.shape[1]} features."
            )

        return self._assign_labels(X, self.centers_)
