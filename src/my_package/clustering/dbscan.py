"""Density-Based Spatial Clustering of Applications with Noise (DBSCAN)."""

from collections import deque

import numpy as np


class DBSCAN:
    """
    Density-Based Spatial Clustering of Applications with Noise (DBSCAN).

    DBSCAN groups together points that are closely packed (points with many
    nearby neighbors) and marks points that lie alone in low-density regions
    as noise (label ``-1``).

    Parameters
    ----------
    eps : float, default=0.5
        The maximum Euclidean distance between two samples for one to be
        considered in the neighborhood of the other.
    min_samples : int, default=5
        The minimum number of samples in an ``eps``-neighborhood (including the
        point itself) for a point to be considered a core point.

    Attributes
    ----------
    labels_ : numpy.ndarray of shape (n_samples,)
        Cluster labels for each sample in the dataset passed to ``train``.
        Noise points are assigned label ``-1``.
    core_sample_indices_ : numpy.ndarray of shape (n_core_samples,)
        Indices of core samples identified during training.
    """

    def __init__(self, eps=0.5, min_samples=5):
        if (
            isinstance(eps, bool)
            or not isinstance(eps, (int, float, np.integer, np.floating))
            or not np.isfinite(eps)
            or eps <= 0
        ):
            raise ValueError("eps must be a positive finite number.")

        if (
            isinstance(min_samples, bool)
            or not isinstance(min_samples, (int, np.integer))
            or min_samples < 1
        ):
            raise ValueError("min_samples must be a positive integer.")

        self.eps = float(eps)
        self.min_samples = int(min_samples)
        self.labels_ = None
        self.core_sample_indices_ = None
        self._n_features = None

    def _get_neighbors(self, X, sample_idx):
        """Return indices of all points within ``eps`` Euclidean distance of ``X[sample_idx]``."""
        distances = np.linalg.norm(X - X[sample_idx], axis=1)
        return np.where(distances <= self.eps)[0]

    def train(self, X):
        """
        Perform DBSCAN clustering on the dataset.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input data to cluster.

        Returns
        -------
        self : object
            Fitted DBSCAN estimator.
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array of shape (n_samples, n_features).")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError(
                "X must be non-empty with at least 1 sample and 1 feature."
            )
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite numeric values.")

        n_samples, n_features = X.shape
        self._n_features = n_features

        # Initialize all labels as -1 (noise) and track visited points separately
        # so unvisited points are never confused with visited noise points.
        self.labels_ = np.full(n_samples, -1, dtype=int)
        visited = np.zeros(n_samples, dtype=bool)
        is_core = np.zeros(n_samples, dtype=bool)
        cluster_id = 0

        for i in range(n_samples):
            if visited[i]:
                continue

            visited[i] = True
            neighbors = self._get_neighbors(X, i)

            if len(neighbors) < self.min_samples:
                # Remains labeled -1 (noise) unless later reached as a border point
                continue

            is_core[i] = True
            self._expand_cluster(X, i, neighbors, cluster_id, visited, is_core)
            cluster_id += 1

        self.core_sample_indices_ = np.where(is_core)[0]
        return self

    def fit(self, X):
        """Alias for ``train(X)``."""
        return self.train(X)

    def _expand_cluster(self, X, sample_idx, neighbors, cluster_id, visited, is_core):
        """Expand a cluster from a core point using all density-reachable points."""
        self.labels_[sample_idx] = cluster_id

        queue = deque(int(idx) for idx in neighbors)
        in_queue = set(queue)

        while queue:
            neighbor_idx = queue.popleft()

            if not visited[neighbor_idx]:
                visited[neighbor_idx] = True
                new_neighbors = self._get_neighbors(X, neighbor_idx)

                if len(new_neighbors) >= self.min_samples:
                    is_core[neighbor_idx] = True
                    for candidate in new_neighbors:
                        candidate_idx = int(candidate)
                        if candidate_idx not in in_queue and (
                            not visited[candidate_idx]
                            or self.labels_[candidate_idx] == -1
                        ):
                            queue.append(candidate_idx)
                            in_queue.add(candidate_idx)

            # Assign cluster label if the point was unvisited or previously marked as noise
            if self.labels_[neighbor_idx] == -1:
                self.labels_[neighbor_idx] = cluster_id

    def predict(self, X=None):
        """
        Return the cluster labels assigned during training.

        DBSCAN is a transductive algorithm and does not assign labels to
        unseen samples; this method returns the fitted training labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features), optional
            Optional input array validated for shape consistency.

        Returns
        -------
        labels : numpy.ndarray of shape (n_samples,)
            Copy of the cluster labels learned during ``train``.
        """
        if self.labels_ is None:
            raise RuntimeError(
                "The model has not been trained yet. Call 'train' first."
            )

        if X is not None:
            X = np.asarray(X, dtype=float)
            if X.ndim != 2 or X.shape[1] != self._n_features:
                raise ValueError(
                    f"X must be a 2D array with {self._n_features} features."
                )

        return self.labels_.copy()

    def fit_predict(self, X):
        """Fit the model on ``X`` and return the assigned cluster labels."""
        return self.train(X).predict()
