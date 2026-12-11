"""Unit and integration tests for the RandomForest classifier."""

from __future__ import annotations

import unittest

import numpy as np

from my_package.trees.random_forest import (
    RandomForest,
    _RandomFeatureClassificationTree,
)


class TestRandomForestValidation(unittest.TestCase):
    """Tests for hyperparameter validation, input guards, and error handling."""

    def test_init_defaults_and_valid_hyperparameters(self) -> None:
        rf_default = RandomForest()
        self.assertEqual(rf_default.n_estimators, 10)
        self.assertEqual(rf_default.max_depth, 10)
        self.assertEqual(rf_default.min_samples_split, 2)
        self.assertIsNone(rf_default.max_features)
        self.assertIsNone(rf_default.random_state)
        self.assertEqual(rf_default.trees, [])
        self.assertIsNone(rf_default.classes_)

        rf_custom = RandomForest(
            n_estimators=np.int64(25),
            max_depth=np.int64(0),
            min_samples_split=np.int64(5),
            max_features=np.int64(3),
            random_state=np.int64(42),
        )
        self.assertEqual(rf_custom.n_estimators, 25)
        self.assertEqual(rf_custom.max_depth, 0)
        self.assertEqual(rf_custom.min_samples_split, 5)
        self.assertEqual(rf_custom.max_features, 3)
        self.assertEqual(rf_custom.random_state, 42)
        for attr in (
            rf_custom.n_estimators,
            rf_custom.max_depth,
            rf_custom.min_samples_split,
            rf_custom.max_features,
            rf_custom.random_state,
        ):
            self.assertIsInstance(attr, int)

    def test_init_invalid_hyperparameters_raise_value_error(self) -> None:
        for bad_n in (0, -1, -10, True, False, 2.5, "10", None, [5]):
            with self.subTest(n_estimators=bad_n), self.assertRaises(ValueError):
                RandomForest(n_estimators=bad_n)

        for bad_depth in (-1, -5, True, False, 3.5, "5", None, [3]):
            with self.subTest(max_depth=bad_depth), self.assertRaises(ValueError):
                RandomForest(max_depth=bad_depth)

        for bad_split in (1, 0, -2, True, False, 2.5, "2", None, [2]):
            with (
                self.subTest(min_samples_split=bad_split),
                self.assertRaises(ValueError),
            ):
                RandomForest(min_samples_split=bad_split)

        for bad_mf in (0, -1, -4, True, False, 1.5, "sqrt", [2]):
            with self.subTest(max_features=bad_mf), self.assertRaises(ValueError):
                RandomForest(max_features=bad_mf)

        for bad_seed in (True, False, 1.5, "42", [1]):
            with self.subTest(random_state=bad_seed), self.assertRaises(ValueError):
                RandomForest(random_state=bad_seed)

    def test_internal_tree_invalid_max_features(self) -> None:
        for bad_mf in (0, -2, True, False, 1.2, "2"):
            with self.subTest(max_features=bad_mf), self.assertRaises(ValueError):
                _RandomFeatureClassificationTree(max_features=bad_mf)

    def test_untrained_model_errors(self) -> None:
        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        y = np.array([0, 1])

        rf = RandomForest()
        with self.assertRaises(ValueError):
            rf.predict(X)
        with self.assertRaises(ValueError):
            rf.predict_proba(X)
        with self.assertRaises(ValueError):
            rf.score(X, y)

    def test_invalid_training_inputs(self) -> None:
        rf = RandomForest(n_estimators=3, random_state=0)

        # Non-2D or empty X
        with self.assertRaises(ValueError):
            rf.train(np.array([1.0, 2.0, 3.0]), np.array([0, 1, 0]))
        with self.assertRaises(ValueError):
            rf.train(np.empty((0, 2)), np.empty((0,)))
        with self.assertRaises(ValueError):
            rf.train(np.empty((2, 0)), np.array([0, 1]))

        # Non-finite values in X
        with self.assertRaises(ValueError):
            rf.train(np.array([[1.0, np.nan], [2.0, 3.0]]), np.array([0, 1]))
        with self.assertRaises(ValueError):
            rf.train(np.array([[1.0, np.inf], [2.0, 3.0]]), np.array([0, 1]))

        # Mismatched y length or wrong dimensions
        with self.assertRaises(ValueError):
            rf.train(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([0]))
        with self.assertRaises(ValueError):
            rf.train(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[0], [1]]))

        # max_features exceeding n_features
        rf_too_many = RandomForest(n_estimators=3, max_features=4, random_state=0)
        with self.assertRaises(ValueError):
            rf_too_many.train(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([0, 1]))

    def test_predict_feature_mismatch_and_invalid_inputs(self) -> None:
        X_train = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        y_train = np.array([0, 0, 1, 1])
        rf = RandomForest(n_estimators=5, random_state=1).train(X_train, y_train)

        with self.assertRaises(ValueError):
            rf.predict(np.array([[0.0, 0.0, 0.0]]))
        with self.assertRaises(ValueError):
            rf.predict_proba(np.array([[0.0]]))
        with self.assertRaises(ValueError):
            rf.predict(np.array([[np.nan, 0.0]]))
        with self.assertRaises(ValueError):
            rf.score(X_train, np.array([0, 1]))

    def test_classes_property_returns_copy(self) -> None:
        X = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
        y = np.array(["cat", "dog", "bird"])
        rf = RandomForest(n_estimators=3, random_state=0).train(X, y)

        classes_view = rf.classes_
        self.assertIsNotNone(classes_view)
        assert classes_view is not None
        np.testing.assert_array_equal(classes_view, np.array(["bird", "cat", "dog"]))

        classes_view[0] = "mutated"
        np.testing.assert_array_equal(rf.classes_, np.array(["bird", "cat", "dog"]))


class TestRandomForestMechanics(unittest.TestCase):
    """Tests for bootstrapping, subsampling, reproducibility, and edge cases."""

    def test_bootstrap_sample_shape_and_sampling_with_replacement(self) -> None:
        rng = np.random.default_rng(10)
        X = rng.normal(size=(100, 4))
        y = np.arange(100)

        rf = RandomForest(random_state=123)
        X_sample, y_sample = rf._bootstrap_sample(X, y)

        self.assertEqual(X_sample.shape, X.shape)
        self.assertEqual(y_sample.shape, y.shape)
        # Every sampled row must match its original row
        for row_s, label_s in zip(X_sample, y_sample):
            np.testing.assert_array_equal(row_s, X[label_s])
        # Sampling 100 items with replacement should produce duplicates
        self.assertLess(len(np.unique(y_sample)), len(y))

    def test_tree_count_and_hyperparameter_propagation(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.normal(size=(40, 9))
        y = (X[:, 0] + X[:, 1] > 0).astype(int)

        rf = RandomForest(
            n_estimators=7,
            max_depth=4,
            min_samples_split=6,
            max_features=None,
            random_state=99,
        )
        returned = rf.train(X, y)
        self.assertIs(returned, rf)
        self.assertEqual(len(rf.trees), 7)
        # max_features config remains None while effective subsampling is sqrt(9) = 3
        self.assertIsNone(rf.max_features)
        self.assertEqual(rf._max_features_used, 3)

        for tree in rf.trees:
            self.assertEqual(tree.max_depth, 4)
            self.assertEqual(tree.min_samples_split, 6)
            self.assertEqual(tree.max_features, 3)

    def test_default_max_features_allows_retraining_on_different_feature_count(
        self,
    ) -> None:
        rng = np.random.default_rng(11)
        X_wide = rng.normal(size=(30, 9))
        y_wide = (X_wide[:, 0] > 0).astype(int)

        X_narrow = rng.normal(size=(30, 2))
        y_narrow = (X_narrow[:, 0] > 0).astype(int)

        rf = RandomForest(n_estimators=5, max_depth=3, random_state=5)
        rf.train(X_wide, y_wide)
        self.assertEqual(rf._max_features_used, 3)

        # Retraining on fewer features must succeed because self.max_features stays None
        rf.train(X_narrow, y_narrow)
        self.assertIsNone(rf.max_features)
        self.assertEqual(rf._max_features_used, 1)
        self.assertEqual(rf.predict(X_narrow).shape, (30,))

    def test_reproducibility_with_random_state_and_aliases(self) -> None:
        rng = np.random.default_rng(21)
        X = rng.normal(size=(60, 5))
        y = np.where(X[:, 0] * X[:, 1] > 0, "pos", "neg")

        rf1 = RandomForest(n_estimators=10, max_depth=5, random_state=42).train(X, y)
        rf2 = RandomForest(
            n_estimators=10, max_depth=5, random_state=42
        ).train_with_data(X, y)
        rf3 = RandomForest(n_estimators=10, max_depth=5, random_state=42).fit(X, y)

        np.testing.assert_array_equal(rf1.predict(X), rf2.predict(X))
        np.testing.assert_array_equal(rf1.predict(X), rf3.predict(X))
        np.testing.assert_allclose(rf1.predict_proba(X), rf2.predict_proba(X))
        np.testing.assert_allclose(rf1.predict_proba(X), rf3.predict_proba(X))

    def test_max_depth_zero_and_large_min_samples_split_create_leaf_only_trees(
        self,
    ) -> None:
        X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
        y = np.array([1, 1, 1, 1, 0])

        rf_zero = RandomForest(n_estimators=5, max_depth=0, random_state=0).train(X, y)
        for tree in rf_zero.trees:
            self.assertIsInstance(tree.tree, dict)
            self.assertIn("value", tree.tree)

        rf_large_split = RandomForest(
            n_estimators=5, max_depth=5, min_samples_split=10, random_state=0
        ).train(X, y)
        for tree in rf_large_split.trees:
            self.assertIsInstance(tree.tree, dict)
            self.assertIn("value", tree.tree)

    def test_single_class_and_constant_features_edge_cases(self) -> None:
        X_single = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        y_single = np.array(["only", "only", "only"])
        rf_single = RandomForest(n_estimators=4, random_state=0).train(
            X_single, y_single
        )
        np.testing.assert_array_equal(rf_single.predict(X_single), y_single)
        np.testing.assert_allclose(rf_single.predict_proba(X_single), np.ones((3, 1)))
        self.assertEqual(rf_single.score(X_single, y_single), 1.0)

        X_const = np.ones((10, 3))
        y_const = np.array([0] * 8 + [1] * 2)
        rf_const = RandomForest(n_estimators=9, max_depth=4, random_state=0).train(
            X_const, y_const
        )
        preds = rf_const.predict(X_const)
        self.assertEqual(preds.shape, (10,))
        self.assertTrue(np.all(np.isin(preds, [0, 1])))


class TestRandomForestClassification(unittest.TestCase):
    """Integration tests on linear, non-linear, and multiclass classification tasks."""

    def test_linearly_separable_binary_classification(self) -> None:
        rng = np.random.default_rng(100)
        X0 = rng.normal(loc=-3.0, scale=0.8, size=(60, 3))
        X1 = rng.normal(loc=3.0, scale=0.8, size=(60, 3))
        X = np.vstack([X0, X1])
        y = np.array([0] * 60 + [1] * 60)

        perm = rng.permutation(len(y))
        X_train, X_test = X[perm[:90]], X[perm[90:]]
        y_train, y_test = y[perm[:90]], y[perm[90:]]

        rf = RandomForest(n_estimators=15, max_depth=6, random_state=42).train(
            X_train, y_train
        )
        self.assertGreaterEqual(rf.score(X_test, y_test), 0.95)

    def test_nonlinear_concentric_rings_with_string_labels(self) -> None:
        rng = np.random.default_rng(42)
        angles_in = rng.uniform(0, 2 * np.pi, 120)
        r_in = rng.uniform(0.0, 1.0, 120)
        X_in = np.column_stack([r_in * np.cos(angles_in), r_in * np.sin(angles_in)])

        angles_out = rng.uniform(0, 2 * np.pi, 120)
        r_out = rng.uniform(1.7, 2.5, 120)
        X_out = np.column_stack(
            [r_out * np.cos(angles_out), r_out * np.sin(angles_out)]
        )

        X = np.vstack([X_in, X_out])
        y = np.array(["bad"] * 120 + ["good"] * 120)

        perm = rng.permutation(len(y))
        X_train, X_test = X[perm[:190]], X[perm[190:]]
        y_train, y_test = y[perm[:190]], y[perm[190:]]

        rf = RandomForest(n_estimators=20, max_depth=8, random_state=7).train(
            X_train, y_train
        )
        preds = rf.predict(X_test)
        probs = rf.predict_proba(X_test)

        self.assertGreaterEqual(rf.score(X_test, y_test), 0.90)
        self.assertEqual(probs.shape, (len(X_test), 2))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(X_test)))
        assert rf.classes_ is not None
        np.testing.assert_array_equal(rf.classes_[np.argmax(probs, axis=1)], preds)

    def test_multiclass_classification_and_probability_alignment(self) -> None:
        rng = np.random.default_rng(55)
        centers = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [5.0, 5.0, -5.0, 2.0],
                [-5.0, 4.0, 5.0, -3.0],
            ]
        )
        X = np.vstack([c + 0.7 * rng.normal(size=(40, 4)) for c in centers])
        y = np.array(["wheat"] * 40 + ["corn"] * 40 + ["soy"] * 40)

        perm = rng.permutation(len(y))
        X_train, X_test = X[perm[:90]], X[perm[90:]]
        y_train, y_test = y[perm[:90]], y[perm[90:]]

        rf = RandomForest(
            n_estimators=15, max_depth=6, max_features=2, random_state=12
        ).train(X_train, y_train)

        preds = rf.predict(X_test)
        probs = rf.predict_proba(X_test)

        self.assertGreaterEqual(rf.score(X_test, y_test), 0.95)
        self.assertEqual(probs.shape, (len(X_test), 3))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(X_test)))
        assert rf.classes_ is not None
        np.testing.assert_array_equal(rf.classes_, np.array(["corn", "soy", "wheat"]))
        np.testing.assert_array_equal(rf.classes_[np.argmax(probs, axis=1)], preds)

    def test_accepts_python_lists_and_single_row_prediction(self) -> None:
        X_list = [[0.0, 0.0], [0.1, 0.2], [5.0, 5.1], [5.2, 4.9]]
        y_list = [0, 0, 1, 1]

        rf = RandomForest(n_estimators=7, max_depth=3, random_state=3).train(
            X_list, y_list
        )
        pred_one = rf.predict([[5.1, 5.0]])
        proba_one = rf.predict_proba([[5.1, 5.0]])

        self.assertEqual(pred_one.shape, (1,))
        self.assertEqual(proba_one.shape, (1, 2))
        self.assertEqual(pred_one[0], 1)


if __name__ == "__main__":
    unittest.main()
