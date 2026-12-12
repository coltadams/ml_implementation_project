"""Unit tests for KMeans clustering implementation."""

from __future__ import annotations

import unittest

import numpy as np

from my_package.clustering.k_means import KMeans


class TestKMeansValidation(unittest.TestCase):
    """Tests for initialization, input validation, and error handling."""

    def test_init_defaults_and_numpy_integers(self) -> None:
        model = KMeans(k=3)
        self.assertEqual(model.k, 3)
        self.assertEqual(model.max_iter, 100)
        self.assertIsNone(model.random_state)
        self.assertIsNone(model.centers_)
        self.assertIsNone(model.labels_)

        custom = KMeans(k=np.int64(4), max_iter=np.int64(50), random_state=7)
        self.assertEqual(custom.k, 4)
        self.assertEqual(custom.max_iter, 50)
        self.assertIsInstance(custom.k, int)
        self.assertIsInstance(custom.max_iter, int)
        self.assertEqual(custom.random_state, 7)

    def test_invalid_init_parameters_raise_value_error(self) -> None:
        for bad_k in (0, -1, -5, 2.5, "3", None):
            with self.subTest(k=bad_k), self.assertRaises(ValueError):
                KMeans(k=bad_k)

        for bad_iter in (0, -10, 10.5, "100", None):
            with self.subTest(max_iter=bad_iter), self.assertRaises(ValueError):
                KMeans(k=2, max_iter=bad_iter)

    def test_fit_invalid_inputs_raise_value_error(self) -> None:
        model = KMeans(k=3, random_state=0)

        # 1D input
        with self.assertRaises(ValueError):
            model.fit(np.array([1.0, 2.0, 3.0]))

        # 3D input
        with self.assertRaises(ValueError):
            model.fit(np.zeros((4, 2, 2)))

        # k greater than number of samples
        with self.assertRaises(ValueError):
            model.fit(np.array([[0.0, 0.0], [1.0, 1.0]]))

    def test_predict_before_fit_raises_runtime_error(self) -> None:
        model = KMeans(k=2)
        with self.assertRaises(RuntimeError):
            model.predict(np.array([[0.0, 0.0]]))

    def test_predict_invalid_inputs_raise_value_error(self) -> None:
        X = np.array([[0.0, 0.0], [0.5, 0.5], [10.0, 10.0], [10.5, 10.5]])
        model = KMeans(k=2, random_state=42).fit(X)

        # 1D input
        with self.assertRaises(ValueError):
            model.predict(np.array([0.0, 0.0]))

        # Wrong number of features
        with self.assertRaises(ValueError):
            model.predict(np.array([[0.0, 0.0, 0.0]]))


class TestKMeansHelpers(unittest.TestCase):
    """Tests for distance calculation, label assignment, and centroid updates."""

    def test_distance_computes_euclidean_norm(self) -> None:
        p1 = np.array([0.0, 0.0])
        p2 = np.array([3.0, 4.0])
        self.assertAlmostEqual(KMeans._distance(p1, p2), 5.0)
        self.assertAlmostEqual(KMeans._distance(p1, p1), 0.0)

        p3 = np.array([1.0, -2.0, 3.0])
        p4 = np.array([4.0, 2.0, 3.0])
        self.assertAlmostEqual(KMeans._distance(p3, p4), 5.0)
        self.assertIsInstance(KMeans._distance(p3, p4), float)

    def test_assign_labels_picks_nearest_center(self) -> None:
        model = KMeans(k=2)
        centers = np.array([[0.0, 0.0], [10.0, 10.0]])
        X = np.array(
            [
                [0.2, -0.1],
                [9.8, 10.3],
                [1.0, 1.0],
                [8.5, 9.0],
            ]
        )
        labels = model._assign_labels(X, centers)
        np.testing.assert_array_equal(labels, np.array([0, 1, 0, 1]))
        self.assertTrue(np.issubdtype(labels.dtype, np.integer))

    def test_update_centers_computes_cluster_means(self) -> None:
        model = KMeans(k=2)
        X = np.array(
            [
                [0.0, 0.0],
                [2.0, 4.0],
                [10.0, 10.0],
                [12.0, 14.0],
            ]
        )
        labels = np.array([0, 0, 1, 1])
        rng = np.random.default_rng(0)

        new_centers = model._update_centers(X, labels, rng)
        expected = np.array([[1.0, 2.0], [11.0, 12.0]])
        np.testing.assert_allclose(new_centers, expected)

    def test_update_centers_handles_empty_cluster_safely(self) -> None:
        model = KMeans(k=3)
        X = np.array(
            [
                [0.0, 0.0],
                [2.0, 2.0],
                [10.0, 10.0],
            ]
        )
        # Cluster 2 has no assigned points
        labels = np.array([0, 0, 1])
        rng = np.random.default_rng(123)

        new_centers = model._update_centers(X, labels, rng)
        self.assertEqual(new_centers.shape, (3, 2))
        self.assertFalse(np.isnan(new_centers).any())
        np.testing.assert_allclose(new_centers[0], np.array([1.0, 1.0]))
        np.testing.assert_allclose(new_centers[1], np.array([10.0, 10.0]))
        # Re-initialized center must be one of the rows of X
        matches_row = any(np.allclose(new_centers[2], row) for row in X)
        self.assertTrue(matches_row)


class TestKMeansClustering(unittest.TestCase):
    """End-to-end tests for fitting, convergence, reproducibility, and prediction."""

    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        self.true_centers = np.array(
            [
                [0.0, 0.0],
                [10.0, 10.0],
                [0.0, 12.0],
            ]
        )
        c0 = rng.normal(loc=self.true_centers[0], scale=0.35, size=(30, 2))
        c1 = rng.normal(loc=self.true_centers[1], scale=0.35, size=(30, 2))
        c2 = rng.normal(loc=self.true_centers[2], scale=0.35, size=(30, 2))
        self.X = np.vstack([c0, c1, c2])

    def test_fit_recovers_well_separated_clusters(self) -> None:
        model = KMeans(k=3, max_iter=100, random_state=42)
        fitted = model.fit(self.X)

        self.assertIs(fitted, model)
        self.assertEqual(model.centers_.shape, (3, 2))
        self.assertEqual(model.labels_.shape, (90,))

        # Each true block of 30 points should share a single unique label
        group_labels = [
            set(model.labels_[0:30]),
            set(model.labels_[30:60]),
            set(model.labels_[60:90]),
        ]
        for group in group_labels:
            self.assertEqual(len(group), 1)
        unique_group_ids = {next(iter(g)) for g in group_labels}
        self.assertEqual(unique_group_ids, {0, 1, 2})

        # Each learned center should closely match its corresponding true center
        for idx, start in enumerate((0, 30, 60)):
            assigned_cluster = model.labels_[start]
            np.testing.assert_allclose(
                model.centers_[assigned_cluster],
                self.true_centers[idx],
                atol=0.25,
            )

    def test_predict_matches_training_clusters_for_nearby_points(self) -> None:
        model = KMeans(k=3, max_iter=100, random_state=42).fit(self.X)

        probes = np.array(
            [
                [0.1, -0.2],
                [9.9, 10.1],
                [-0.2, 11.8],
            ]
        )
        preds = model.predict(probes)
        expected = np.array([model.labels_[0], model.labels_[30], model.labels_[60]])
        np.testing.assert_array_equal(preds, expected)

    def test_predict_on_training_data_matches_labels(self) -> None:
        model = KMeans(k=3, max_iter=100, random_state=7).fit(self.X)
        np.testing.assert_array_equal(model.predict(self.X), model.labels_)

    def test_reproducibility_with_random_state(self) -> None:
        m1 = KMeans(k=3, max_iter=100, random_state=1234).fit(self.X)
        m2 = KMeans(k=3, max_iter=100, random_state=1234).fit(self.X)

        np.testing.assert_allclose(m1.centers_, m2.centers_)
        np.testing.assert_array_equal(m1.labels_, m2.labels_)

    def test_single_cluster_k_equals_one(self) -> None:
        model = KMeans(k=1, random_state=0).fit(self.X)
        np.testing.assert_array_equal(model.labels_, np.zeros(len(self.X), dtype=int))
        np.testing.assert_allclose(model.centers_[0], np.mean(self.X, axis=0))

    def test_k_equals_number_of_samples(self) -> None:
        X_small = np.array(
            [
                [0.0, 0.0],
                [5.0, 0.0],
                [0.0, 5.0],
                [5.0, 5.0],
            ]
        )
        model = KMeans(k=4, random_state=0).fit(X_small)
        self.assertEqual(len(set(model.labels_)), 4)
        # Every point should match its assigned center exactly
        for i, point in enumerate(X_small):
            np.testing.assert_allclose(model.centers_[model.labels_[i]], point)

    def test_accepts_python_list_inputs(self) -> None:
        X_list = [[0.0, 0.0], [0.1, 0.1], [10.0, 10.0], [10.1, 10.1]]
        model = KMeans(k=2, random_state=0).fit(X_list)
        preds = model.predict([[0.05, 0.05], [10.05, 10.05]])
        self.assertEqual(preds.shape, (2,))
        self.assertNotEqual(preds[0], preds[1])

    def test_max_iter_one_completes_valid_fit(self) -> None:
        model = KMeans(k=3, max_iter=1, random_state=42).fit(self.X)
        self.assertEqual(model.centers_.shape, (3, 2))
        self.assertEqual(model.labels_.shape, (len(self.X),))
        np.testing.assert_array_equal(model.predict(self.X), model.labels_)


if __name__ == "__main__":
    unittest.main()
