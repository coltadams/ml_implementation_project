"""Unit and integration tests for the KNearestNeighbors classifier."""

from __future__ import annotations

import unittest

import numpy as np

from my_package.neighbors.k_nearest_neighbors import KNearestNeighbors


class TestKNearestNeighborsValidation(unittest.TestCase):
    """Tests for hyperparameter validation, input guards, and error handling."""

    def test_init_defaults_and_valid_k(self) -> None:
        knn_default = KNearestNeighbors()
        self.assertEqual(knn_default.k, 5)
        self.assertIsNone(knn_default.classes_)

        knn_custom = KNearestNeighbors(k=3)
        self.assertEqual(knn_custom.k, 3)

        knn_np_int = KNearestNeighbors(k=np.int64(7))
        self.assertEqual(knn_np_int.k, 7)
        self.assertIsInstance(knn_np_int.k, int)

    def test_init_invalid_k_raises_value_error(self) -> None:
        for invalid_k in (0, -1, -10, True, False, 2.5, 3.0, "5", None, [3]):
            with self.subTest(k=invalid_k), self.assertRaises(ValueError):
                KNearestNeighbors(k=invalid_k)

    def test_untrained_model_errors(self) -> None:
        knn = KNearestNeighbors(k=3)
        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        y = np.array(["a", "b"])

        with self.assertRaises(ValueError):
            knn.predict(X)
        with self.assertRaises(ValueError):
            knn.predict_proba(X)
        with self.assertRaises(ValueError):
            knn.score(X, y)

    def test_train_invalid_feature_matrix(self) -> None:
        knn = KNearestNeighbors(k=1)

        invalid_inputs = [
            ([1.0, 2.0], [0, 1]),  # 1D X
            (np.ones((2, 2, 2)), [0, 1]),  # 3D X
            (np.empty((0, 2)), []),  # empty rows
            (np.empty((2, 0)), [0, 1]),  # empty columns
            ([[1.0, np.nan], [2.0, 3.0]], [0, 1]),  # NaN
            ([[1.0, np.inf], [2.0, 3.0]], [0, 1]),  # +Inf
            ([[1.0, -np.inf], [2.0, 3.0]], [0, 1]),  # -Inf
            ([["x", "y"], ["z", "w"]], [0, 1]),  # non-numeric
        ]
        for X_bad, y_bad in invalid_inputs:
            with self.subTest(X=X_bad), self.assertRaises(ValueError):
                knn.train_with_data(X_bad, y_bad)

    def test_train_invalid_targets_and_k_exceeds_samples(self) -> None:
        X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])

        # k > n_samples
        with self.assertRaises(ValueError):
            KNearestNeighbors(k=4).train_with_data(X, ["a", "b", "a"])

        knn = KNearestNeighbors(k=2)
        invalid_targets = [
            ["a", "b"],  # wrong length
            [["a"], ["b"], ["a"]],  # 2D y
            np.array([0.0, np.nan, 1.0]),  # float NaN
            np.array([0.0, np.inf, 1.0]),  # float Inf
            np.array(["a", None, "b"], dtype=object),  # None in object array
            np.array(["a", np.nan, "b"], dtype=object),  # NaN in object array
        ]
        for y_bad in invalid_targets:
            with self.subTest(y=y_bad), self.assertRaises(ValueError):
                knn.train_with_data(X, y_bad)

    def test_predict_and_score_input_errors(self) -> None:
        X_train = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
        y_train = np.array(["bad", "good", "good"])
        knn = KNearestNeighbors(k=2).train_with_data(X_train, y_train)

        for X_bad in (
            np.ones((2, 2)),  # wrong feature count
            np.ones((2, 4)),  # wrong feature count
            np.ones(3),  # 1D input
            np.empty((0, 3)),  # empty rows
            np.array([[1.0, np.nan, 0.0]]),  # NaN
            np.array([[1.0, np.inf, 0.0]]),  # Inf
            [["a", "b", "c"]],  # non-numeric
        ):
            with self.subTest(X_bad=X_bad):
                with self.assertRaises(ValueError):
                    knn.predict(X_bad)
                with self.assertRaises(ValueError):
                    knn.predict_proba(X_bad)

        # Mismatched or 2D y in score
        with self.assertRaises(ValueError):
            knn.score(X_train, np.array(["bad", "good"]))
        with self.assertRaises(ValueError):
            knn.score(X_train, np.array([["bad"], ["good"], ["good"]]))


class TestKNearestNeighborsBehavior(unittest.TestCase):
    """Tests for distance math, neighbor voting, probabilities, and edge cases."""

    def test_euclidean_distance(self) -> None:
        p1 = np.array([1.0, 2.0])
        p2 = np.array([4.0, 6.0])
        self.assertAlmostEqual(KNearestNeighbors._euclidean_distance(p1, p2), 5.0)
        self.assertAlmostEqual(KNearestNeighbors._euclidean_distance(p1, p1), 0.0)

        p3 = np.array([-1.0, 0.0, 2.0, -3.0])
        p4 = np.array([1.0, 2.0, 0.0, -1.0])
        # sqrt(4 + 4 + 4 + 4) = 4.0
        self.assertAlmostEqual(KNearestNeighbors._euclidean_distance(p3, p4), 4.0)

    def test_defensive_copies_on_training_data_and_classes(self) -> None:
        X_train = np.array([[0.0, 0.0], [0.1, 0.1], [10.0, 10.0], [10.1, 10.1]])
        y_train = np.array(["bad", "bad", "good", "good"])

        knn = KNearestNeighbors(k=2)
        returned = knn.train_with_data(X_train, y_train)
        self.assertIs(returned, knn)

        # Mutate caller's original arrays after training
        X_train[:] = 999.0
        y_train[:] = "corrupted"

        preds = knn.predict(np.array([[0.05, 0.05], [10.05, 10.05]]))
        self.assertEqual(list(preds), ["bad", "good"])

        # Mutate returned classes_ copy
        classes_copy = knn.classes_
        self.assertIsNotNone(classes_copy)
        classes_copy[0] = "mutated"
        self.assertEqual(list(knn.classes_), ["bad", "good"])

    def test_fit_alias_and_python_list_inputs(self) -> None:
        X_train = [[0, 0], [0, 1], [5, 5], [5, 6]]
        y_train = ["low", "low", "high", "high"]
        X_test = [[0.2, 0.3], [4.9, 5.2]]
        y_test = ["low", "high"]

        knn_train = KNearestNeighbors(k=2).train_with_data(X_train, y_train)
        knn_fit = KNearestNeighbors(k=2).fit(X_train, y_train)

        self.assertTrue(
            np.array_equal(knn_train.predict(X_test), knn_fit.predict(X_test))
        )
        self.assertTrue(
            np.allclose(knn_train.predict_proba(X_test), knn_fit.predict_proba(X_test))
        )
        self.assertEqual(knn_fit.score(X_test, y_test), 1.0)

    def test_k_equals_one_exact_nearest_neighbor(self) -> None:
        X_train = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]])
        y_train = np.array([0, 1, 2, 3])

        knn = KNearestNeighbors(k=1).train_with_data(X_train, y_train)
        self.assertEqual(knn.score(X_train, y_train), 1.0)

        X_query = np.array([[0.1, 0.2], [1.9, 0.1], [0.2, 1.8], [1.7, 1.9]])
        self.assertEqual(list(knn.predict(X_query)), [0, 1, 2, 3])
        self.assertTrue(np.allclose(knn.predict_proba(X_query), np.eye(4)))

    def test_binary_classification_and_exact_vote_probabilities(self) -> None:
        X_train = np.array(
            [
                [0.0, 0.0],  # dist 0 from origin -> bad
                [1.0, 0.0],  # dist 1 -> good
                [0.0, 2.0],  # dist 2 -> good
                [5.0, 5.0],  # far -> bad
            ]
        )
        y_train = np.array(["bad", "good", "good", "bad"])

        knn = KNearestNeighbors(k=3).train_with_data(X_train, y_train)
        self.assertEqual(list(knn.classes_), ["bad", "good"])

        # Nearest 3 to [0, 0] are ["bad", "good", "good"] -> 1/3 bad, 2/3 good
        probs = knn.predict_proba(np.array([[0.0, 0.0]]))
        self.assertEqual(probs.shape, (1, 2))
        self.assertTrue(np.allclose(probs, [[1.0 / 3.0, 2.0 / 3.0]]))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))
        self.assertEqual(list(knn.predict(np.array([[0.0, 0.0]]))), ["good"])

    def test_tie_breaking_is_deterministic_by_sorted_class_order(self) -> None:
        X_train = np.array([[0.0, 0.0], [2.0, 0.0]])
        y_train = np.array(["zebra", "apple"])

        # At midpoint [1.0, 0.0], 1 vote each for "apple" and "zebra"
        knn = KNearestNeighbors(k=2).train_with_data(X_train, y_train)
        preds = knn.predict(np.array([[1.0, 0.0]]))
        probs = knn.predict_proba(np.array([[1.0, 0.0]]))

        self.assertEqual(list(knn.classes_), ["apple", "zebra"])
        self.assertEqual(list(preds), ["apple"])
        self.assertTrue(np.allclose(probs, [[0.5, 0.5]]))

    def test_larger_k_smooths_isolated_outlier(self) -> None:
        # Cluster around (0, 0) labeled "good", with one mislabeled "bad" outlier at (0, 0)
        X_train = np.array(
            [
                [0.0, 0.0],  # outlier
                [0.1, 0.0],
                [-0.1, 0.0],
                [0.0, 0.1],
                [0.0, -0.1],
                [5.0, 5.0],
            ]
        )
        y_train = np.array(["bad", "good", "good", "good", "good", "bad"])
        query = np.array([[0.01, 0.01]])

        knn_1 = KNearestNeighbors(k=1).train_with_data(X_train, y_train)
        knn_5 = KNearestNeighbors(k=5).train_with_data(X_train, y_train)

        self.assertEqual(list(knn_1.predict(query)), ["bad"])
        self.assertEqual(list(knn_5.predict(query)), ["good"])
        self.assertTrue(np.allclose(knn_5.predict_proba(query), [[0.2, 0.8]]))

    def test_k_equals_n_samples_returns_global_majority(self) -> None:
        X_train = np.array([[0.0], [1.0], [2.0], [100.0]])
        y_train = np.array(["A", "B", "B", "B"])

        knn = KNearestNeighbors(k=4).train_with_data(X_train, y_train)
        X_test = np.array([[0.0], [100.0]])

        self.assertEqual(list(knn.predict(X_test)), ["B", "B"])
        self.assertTrue(
            np.allclose(knn.predict_proba(X_test), [[0.25, 0.75], [0.25, 0.75]])
        )

    def test_single_class_dataset(self) -> None:
        X_train = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
        y_train = np.array(["only", "only", "only"])

        knn = KNearestNeighbors(k=2).train_with_data(X_train, y_train)
        self.assertEqual(list(knn.classes_), ["only"])
        self.assertEqual(list(knn.predict(np.array([[10.0, 10.0]]))), ["only"])
        self.assertTrue(
            np.allclose(knn.predict_proba(np.array([[10.0, 10.0]])), [[1.0]])
        )
        self.assertEqual(knn.score(X_train, y_train), 1.0)

    def test_multiclass_well_separated_clusters(self) -> None:
        rng = np.random.default_rng(7)
        centers = np.array([[0.0, 0.0], [5.0, 5.0], [-5.0, 5.0]])
        X = np.vstack([c + 0.5 * rng.normal(size=(40, 2)) for c in centers])
        y = np.array(["wheat"] * 40 + ["corn"] * 40 + ["soy"] * 40)

        idx = rng.permutation(len(y))
        X_train, X_test = X[idx[:90]], X[idx[90:]]
        y_train, y_test = y[idx[:90]], y[idx[90:]]

        knn = KNearestNeighbors(k=5).train_with_data(X_train, y_train)
        probs = knn.predict_proba(X_test)

        self.assertEqual(probs.shape, (30, 3))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))
        self.assertGreater(knn.score(X_test, y_test), 0.96)

    def test_nonlinear_concentric_rings_boundary(self) -> None:
        """Verify KNN captures non-linear class boundaries without feature engineering."""
        rng = np.random.default_rng(42)
        angles_inner = rng.uniform(0.0, 2.0 * np.pi, size=150)
        radii_inner = rng.uniform(0.0, 1.0, size=150)
        X_inner = np.column_stack(
            [radii_inner * np.cos(angles_inner), radii_inner * np.sin(angles_inner)]
        )

        angles_outer = rng.uniform(0.0, 2.0 * np.pi, size=150)
        radii_outer = rng.uniform(1.6, 2.4, size=150)
        X_outer = np.column_stack(
            [radii_outer * np.cos(angles_outer), radii_outer * np.sin(angles_outer)]
        )

        X = np.vstack([X_inner, X_outer])
        y = np.array(["inner"] * 150 + ["outer"] * 150)

        idx = rng.permutation(len(y))
        X_train, X_test = X[idx[:240]], X[idx[240:]]
        y_train, y_test = y[idx[:240]], y[idx[240:]]

        knn = KNearestNeighbors(k=5).train_with_data(X_train, y_train)
        self.assertGreater(knn.score(X_test, y_test), 0.95)

    def test_retraining_overwrites_previous_state(self) -> None:
        knn = KNearestNeighbors(k=1)
        knn.train_with_data(
            np.array([[0.0, 0.0], [1.0, 1.0]]), np.array(["old_a", "old_b"])
        )
        self.assertEqual(list(knn.classes_), ["old_a", "old_b"])

        # Retrain with a different feature count and label set
        knn.train_with_data(
            np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]]),
            np.array(["new_x", "new_y"]),
        )
        self.assertEqual(list(knn.classes_), ["new_x", "new_y"])
        self.assertEqual(
            list(knn.predict(np.array([[0.1, 0.1, 0.1], [4.9, 4.9, 4.9]]))),
            ["new_x", "new_y"],
        )
        with self.assertRaises(ValueError):
            knn.predict(np.array([[0.0, 0.0]]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
