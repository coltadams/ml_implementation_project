"""Unit and integration tests for DBSCAN clustering."""

from __future__ import annotations

import unittest

import numpy as np

from my_package.clustering.dbscan import DBSCAN

try:
    from sklearn.cluster import DBSCAN as SklearnDBSCAN
    from sklearn.datasets import load_wine, make_blobs, make_circles, make_moons

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class TestDBSCANValidation(unittest.TestCase):
    """Tests for initialization, invalid inputs, and unfitted model guards."""

    def test_init_defaults_and_numpy_types(self) -> None:
        model_default = DBSCAN()
        self.assertEqual(model_default.eps, 0.5)
        self.assertEqual(model_default.min_samples, 5)
        self.assertIsNone(model_default.labels_)
        self.assertIsNone(model_default.core_sample_indices_)

        model_np = DBSCAN(eps=np.float32(1.25), min_samples=np.int64(3))
        self.assertAlmostEqual(model_np.eps, 1.25)
        self.assertEqual(model_np.min_samples, 3)
        self.assertIsInstance(model_np.eps, float)
        self.assertIsInstance(model_np.min_samples, int)

    def test_invalid_eps_raises_value_error(self) -> None:
        for bad_eps in (
            0,
            0.0,
            -0.5,
            np.nan,
            np.inf,
            -np.inf,
            "0.5",
            None,
            True,
            False,
        ):
            with self.subTest(eps=bad_eps), self.assertRaises(ValueError):
                DBSCAN(eps=bad_eps)

    def test_invalid_min_samples_raises_value_error(self) -> None:
        for bad_min in (0, -1, -5, 2.5, "5", None, True, False):
            with self.subTest(min_samples=bad_min), self.assertRaises(ValueError):
                DBSCAN(min_samples=bad_min)

    def test_train_invalid_inputs_raise_value_error(self) -> None:
        model = DBSCAN(eps=0.5, min_samples=2)

        # 1D input
        with self.assertRaises(ValueError):
            model.train(np.array([1.0, 2.0, 3.0]))

        # 3D input
        with self.assertRaises(ValueError):
            model.train(np.zeros((4, 3, 2)))

        # Empty inputs
        with self.assertRaises(ValueError):
            model.train(np.empty((0, 2)))

        with self.assertRaises(ValueError):
            model.train(np.empty((3, 0)))

        # Non-finite values (NaN / Inf)
        with self.assertRaises(ValueError):
            model.train(np.array([[0.0, 1.0], [np.nan, 2.0]]))

        with self.assertRaises(ValueError):
            model.train(np.array([[0.0, 1.0], [np.inf, 2.0]]))

    def test_predict_before_train_and_invalid_shape_raise_errors(self) -> None:
        model = DBSCAN(eps=0.5, min_samples=2)

        # Calling predict before train raises RuntimeError
        with self.assertRaises(RuntimeError):
            model.predict()

        with self.assertRaises(RuntimeError):
            model.predict(np.array([[0.0, 0.0], [0.1, 0.1]]))

        # Once trained, passing mismatched dimensions to predict raises ValueError
        X = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0]])
        model.train(X)

        with self.assertRaises(ValueError):
            model.predict(np.array([0.0, 0.0]))

        with self.assertRaises(ValueError):
            model.predict(np.zeros((2, 2, 1)))

        with self.assertRaises(ValueError):
            model.predict(np.array([[0.0, 0.0, 0.0]]))


class TestDBSCANAnalyticalExamples(unittest.TestCase):
    """Small hand-verifiable examples with exact cluster, border, and noise assignments."""

    def test_two_separated_clusters_with_outliers(self) -> None:
        # Cluster 0 near (0, 0), Cluster 1 near (10, 10), and two isolated outliers.
        X = np.array(
            [
                [0.0, 0.0],
                [0.2, 0.1],
                [-0.1, 0.2],
                [10.0, 10.0],
                [10.1, 9.9],
                [9.9, 10.2],
                [50.0, 50.0],
                [-20.0, 5.0],
            ]
        )
        model = DBSCAN(eps=0.5, min_samples=3).train(X)

        np.testing.assert_array_equal(model.labels_, [0, 0, 0, 1, 1, 1, -1, -1])
        np.testing.assert_array_equal(model.core_sample_indices_, [0, 1, 2, 3, 4, 5])

    def test_all_points_noise_when_sparse(self) -> None:
        X = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [15.0, 0.0]])
        model = DBSCAN(eps=1.0, min_samples=2).train(X)

        np.testing.assert_array_equal(model.labels_, [-1, -1, -1, -1])
        self.assertEqual(model.core_sample_indices_.size, 0)

    def test_single_cluster_when_all_points_within_eps(self) -> None:
        X = np.array([[0.0, 0.0], [0.2, 0.0], [0.0, 0.2], [0.2, 0.2]])
        model = DBSCAN(eps=0.5, min_samples=3).train(X)

        np.testing.assert_array_equal(model.labels_, [0, 0, 0, 0])
        np.testing.assert_array_equal(model.core_sample_indices_, [0, 1, 2, 3])

    def test_min_samples_one_places_every_isolated_point_in_own_cluster(self) -> None:
        X = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
        model = DBSCAN(eps=0.5, min_samples=1).train(X)

        np.testing.assert_array_equal(model.labels_, [0, 1, 2])
        np.testing.assert_array_equal(model.core_sample_indices_, [0, 1, 2])


class TestDBSCANCoreComputations(unittest.TestCase):
    """Unit tests verifying neighborhood queries, reachability, and border relabeling."""

    def test_get_neighbors_exact_boundary_inclusive(self) -> None:
        # Distances from index 0: 0.0, 1.0 (exact boundary), 1.0 + 1e-6 (outside), 0.6 (inside)
        X = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0 + 1e-6, 0.0],
                [0.0, 0.6],
            ]
        )
        model = DBSCAN(eps=1.0, min_samples=2)
        neighbors = model._get_neighbors(X, 0)

        np.testing.assert_array_equal(neighbors, [0, 1, 3])

    def test_multi_hop_density_reachable_chain_merges_into_one_cluster(self) -> None:
        # Points spaced 0.9 apart along x-axis with eps=1.0 and min_samples=2.
        # Endpoints are 3.6 apart (> eps) yet density-connected through intermediate points.
        X = np.array(
            [
                [0.0, 0.0],
                [0.9, 0.0],
                [1.8, 0.0],
                [2.7, 0.0],
                [3.6, 0.0],
                [10.0, 10.0],
            ]
        )
        model = DBSCAN(eps=1.0, min_samples=2).train(X)

        np.testing.assert_array_equal(model.labels_, [0, 0, 0, 0, 0, -1])
        np.testing.assert_array_equal(model.core_sample_indices_, [0, 1, 2, 3, 4])

    def test_noise_point_visited_first_reassigned_as_border_point(self) -> None:
        # Index 0 at x=0.0 has only {0, 1} within eps=1.0 (< min_samples=3), so it is
        # initially marked as noise. Indices 1, 2, 3 are core points, and index 1 reaches
        # index 0, so index 0 must be relabeled to cluster 0 as a non-core border point.
        X = np.array(
            [
                [0.0, 0.0],
                [0.8, 0.0],
                [1.4, 0.0],
                [1.6, 0.0],
                [5.0, 5.0],
            ]
        )
        model = DBSCAN(eps=1.0, min_samples=3).train(X)

        np.testing.assert_array_equal(model.labels_, [0, 0, 0, 0, -1])
        np.testing.assert_array_equal(model.core_sample_indices_, [1, 2, 3])

    def test_duplicate_points_accumulate_density(self) -> None:
        X = np.array(
            [
                [1.0, 1.0],
                [1.0, 1.0],
                [1.0, 1.0],
                [4.0, 4.0],
            ]
        )
        model = DBSCAN(eps=0.1, min_samples=3).train(X)

        np.testing.assert_array_equal(model.labels_, [0, 0, 0, -1])
        np.testing.assert_array_equal(model.core_sample_indices_, [0, 1, 2])

    def test_single_sample_dataset_behavior(self) -> None:
        X = np.array([[2.0, -3.0]])

        model_core = DBSCAN(eps=0.5, min_samples=1).train(X)
        np.testing.assert_array_equal(model_core.labels_, [0])
        np.testing.assert_array_equal(model_core.core_sample_indices_, [0])

        model_noise = DBSCAN(eps=0.5, min_samples=2).train(X)
        np.testing.assert_array_equal(model_noise.labels_, [-1])
        self.assertEqual(model_noise.core_sample_indices_.size, 0)


class TestDBSCANContractAndDeterminism(unittest.TestCase):
    """Tests for output shapes, dtypes, API contracts, and deterministic execution."""

    def test_output_shapes_dtypes_chaining_and_predict_returns_copy(self) -> None:
        X = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.1, 0.1, 0.0],
                [0.2, 0.0, 0.1],
                [5.0, 5.0, 5.0],
            ]
        )
        model = DBSCAN(eps=0.5, min_samples=2)
        trained = model.train(X)

        self.assertIs(trained, model)
        self.assertEqual(model.labels_.shape, (4,))
        self.assertTrue(np.issubdtype(model.labels_.dtype, np.integer))
        self.assertEqual(model.core_sample_indices_.ndim, 1)
        self.assertTrue(np.issubdtype(model.core_sample_indices_.dtype, np.integer))

        preds = model.predict(X)
        np.testing.assert_array_equal(preds, model.labels_)
        preds[0] = 999
        self.assertNotEqual(model.labels_[0], 999)

    def test_fit_alias_and_fit_predict_consistency(self) -> None:
        rng = np.random.default_rng(11)
        X = np.vstack(
            [rng.normal(0.0, 0.2, size=(15, 3)), rng.normal(4.0, 0.2, size=(15, 3))]
        )

        m_train = DBSCAN(eps=0.6, min_samples=4)
        self.assertIs(m_train.train(X), m_train)
        labels_train = m_train.predict(X)

        m_fit = DBSCAN(eps=0.6, min_samples=4)
        self.assertIs(m_fit.fit(X), m_fit)
        labels_fit = m_fit.predict()

        m_fp = DBSCAN(eps=0.6, min_samples=4)
        labels_fp = m_fp.fit_predict(X)

        np.testing.assert_array_equal(labels_train, labels_fit)
        np.testing.assert_array_equal(labels_train, labels_fp)
        np.testing.assert_array_equal(
            m_train.core_sample_indices_, m_fit.core_sample_indices_
        )
        np.testing.assert_array_equal(
            m_train.core_sample_indices_, m_fp.core_sample_indices_
        )

    def test_accepts_python_list_inputs(self) -> None:
        X_list = [
            [0.0, 0.0],
            [0.1, 0.0],
            [0.0, 0.1],
            [3.0, 3.0],
        ]
        model = DBSCAN(eps=0.3, min_samples=2)
        labels = model.fit_predict(X_list)

        np.testing.assert_array_equal(labels, [0, 0, 0, -1])

    def test_deterministic_across_repeated_runs(self) -> None:
        rng = np.random.default_rng(2026)
        X = np.vstack(
            [
                rng.normal(0.0, 0.3, size=(25, 4)),
                rng.normal(3.0, 0.3, size=(25, 4)),
                rng.uniform(-4.0, 6.0, size=(5, 4)),
            ]
        )

        m1 = DBSCAN(eps=0.9, min_samples=4).train(X)
        m2 = DBSCAN(eps=0.9, min_samples=4).train(X)

        np.testing.assert_array_equal(m1.labels_, m2.labels_)
        np.testing.assert_array_equal(m1.core_sample_indices_, m2.core_sample_indices_)


@unittest.skipUnless(HAS_SKLEARN, "scikit-learn is not installed")
class TestDBSCANSklearnComparison(unittest.TestCase):
    """Parity tests comparing DBSCAN against scikit-learn's DBSCAN implementation."""

    def _assert_matches_sklearn(
        self,
        X: np.ndarray,
        eps: float,
        min_samples: int,
    ) -> None:
        ours = DBSCAN(eps=eps, min_samples=min_samples).train(X)
        sk = SklearnDBSCAN(eps=eps, min_samples=min_samples, metric="euclidean").fit(X)

        np.testing.assert_array_equal(
            ours.core_sample_indices_, sk.core_sample_indices_
        )
        np.testing.assert_array_equal(ours.labels_, sk.labels_)

    def test_matches_sklearn_on_blobs_with_outliers(self) -> None:
        X, _ = make_blobs(n_samples=120, centers=3, cluster_std=0.4, random_state=42)
        outliers = np.array([[15.0, 15.0], [-15.0, -15.0], [15.0, -15.0]])
        X_full = np.vstack([X, outliers])

        self._assert_matches_sklearn(X_full, eps=0.8, min_samples=5)

    def test_matches_sklearn_on_nonlinear_moons_and_circles(self) -> None:
        X_moons, _ = make_moons(n_samples=160, noise=0.05, random_state=7)
        X_moons = np.vstack([X_moons, [[2.5, 2.5], [-2.0, -2.0]]])
        self._assert_matches_sklearn(X_moons, eps=0.22, min_samples=5)

        X_circles, _ = make_circles(
            n_samples=160, factor=0.45, noise=0.05, random_state=7
        )
        self._assert_matches_sklearn(X_circles, eps=0.22, min_samples=5)

    def test_matches_sklearn_on_standardized_wine_dataset(self) -> None:
        wine = load_wine()
        X_raw = wine.data.astype(float)
        X_scaled = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)

        self._assert_matches_sklearn(X_scaled, eps=2.4, min_samples=5)


if __name__ == "__main__":
    unittest.main()
