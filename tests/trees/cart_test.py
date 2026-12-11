"""Unit and integration tests for CART (RegressionTree and ClassificationTree)."""

from __future__ import annotations

import unittest

import numpy as np

from my_package.trees.cart import ClassificationTree, RegressionTree


class TestCARTValidation(unittest.TestCase):
    """Tests for hyperparameter validation, input guards, and error handling."""

    def test_init_defaults_and_valid_hyperparameters(self) -> None:
        for cls in (RegressionTree, ClassificationTree):
            with self.subTest(cls=cls.__name__):
                default_tree = cls()
                self.assertEqual(default_tree.max_depth, 5)
                self.assertEqual(default_tree.min_samples_split, 2)
                self.assertIsNone(default_tree.tree)

                custom_tree = cls(max_depth=0, min_samples_split=np.int64(4))
                self.assertEqual(custom_tree.max_depth, 0)
                self.assertEqual(custom_tree.min_samples_split, 4)
                self.assertIsInstance(custom_tree.max_depth, int)
                self.assertIsInstance(custom_tree.min_samples_split, int)

        self.assertIsNone(ClassificationTree().classes_)

    def test_init_invalid_hyperparameters_raise_value_error(self) -> None:
        for cls in (RegressionTree, ClassificationTree):
            for bad_depth in (-1, -10, True, False, 2.5, "5", None, [3]):
                with (
                    self.subTest(cls=cls.__name__, max_depth=bad_depth),
                    self.assertRaises(ValueError),
                ):
                    cls(max_depth=bad_depth)

            for bad_split in (1, 0, -3, True, False, 2.5, "2", None, [2]):
                with (
                    self.subTest(cls=cls.__name__, min_samples_split=bad_split),
                    self.assertRaises(ValueError),
                ):
                    cls(min_samples_split=bad_split)

    def test_untrained_model_errors(self) -> None:
        X = np.array([[1.0, 2.0], [3.0, 4.0]])

        reg = RegressionTree()
        with self.assertRaises(ValueError):
            reg.predict(X)
        with self.assertRaises(ValueError):
            reg.score(X, np.array([1.0, 2.0]))

        clf = ClassificationTree()
        with self.assertRaises(ValueError):
            clf.predict(X)
        with self.assertRaises(ValueError):
            clf.predict_proba(X)
        with self.assertRaises(ValueError):
            clf.score(X, np.array(["a", "b"]))

    def test_train_invalid_feature_matrix(self) -> None:
        invalid_inputs = [
            ([1.0, 2.0], [0.0, 1.0]),  # 1D X
            (np.ones((2, 2, 2)), [0.0, 1.0]),  # 3D X
            (np.empty((0, 2)), []),  # empty rows
            (np.empty((2, 0)), [0.0, 1.0]),  # empty columns
            ([[1.0, np.nan], [2.0, 3.0]], [0.0, 1.0]),  # NaN
            ([[1.0, np.inf], [2.0, 3.0]], [0.0, 1.0]),  # +Inf
            ([[1.0, -np.inf], [2.0, 3.0]], [0.0, 1.0]),  # -Inf
            ([["x", "y"], ["z", "w"]], [0.0, 1.0]),  # non-numeric
        ]
        for cls in (RegressionTree, ClassificationTree):
            tree = cls()
            for X_bad, y_bad in invalid_inputs:
                with (
                    self.subTest(cls=cls.__name__, X=X_bad),
                    self.assertRaises(ValueError),
                ):
                    tree.train(X_bad, y_bad)

    def test_train_invalid_targets(self) -> None:
        X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])

        reg = RegressionTree()
        for y_bad in (
            [1.0, 2.0],  # wrong length
            [[1.0], [2.0], [3.0]],  # 2D y
            np.array([1.0, np.nan, 3.0]),  # NaN
            np.array([1.0, np.inf, 3.0]),  # Inf
            ["a", "b", "c"],  # non-numeric for regression
        ):
            with (
                self.subTest(model="RegressionTree", y=y_bad),
                self.assertRaises(ValueError),
            ):
                reg.train(X, y_bad)

        clf = ClassificationTree()
        for y_bad in (
            ["a", "b"],  # wrong length
            [["a"], ["b"], ["a"]],  # 2D y
            np.array([0.0, np.nan, 1.0]),  # float NaN
            np.array([0.0, np.inf, 1.0]),  # float Inf
            np.array(["a", None, "b"], dtype=object),  # None in object array
            np.array(["a", np.nan, "b"], dtype=object),  # NaN in object array
        ):
            with (
                self.subTest(model="ClassificationTree", y=y_bad),
                self.assertRaises(ValueError),
            ):
                clf.train(X, y_bad)

    def test_predict_and_score_input_errors(self) -> None:
        X_train = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
        reg = RegressionTree().train(X_train, np.array([1.0, 2.0, 3.0]))
        clf = ClassificationTree().train(X_train, np.array(["bad", "good", "good"]))

        bad_X_cases = (
            np.ones((2, 2)),  # too few features
            np.ones((2, 4)),  # too many features
            np.ones(3),  # 1D input
            np.empty((0, 3)),  # empty rows
            np.array([[1.0, np.nan, 0.0]]),  # NaN
            np.array([[1.0, np.inf, 0.0]]),  # Inf
            [["a", "b", "c"]],  # non-numeric
        )
        for X_bad in bad_X_cases:
            with self.subTest(X_bad=X_bad):
                with self.assertRaises(ValueError):
                    reg.predict(X_bad)
                with self.assertRaises(ValueError):
                    clf.predict(X_bad)
                with self.assertRaises(ValueError):
                    clf.predict_proba(X_bad)

        with self.assertRaises(ValueError):
            reg.score(X_train, np.array([1.0, 2.0]))
        with self.assertRaises(ValueError):
            reg.score(X_train, np.array(["a", "b", "c"]))
        with self.assertRaises(ValueError):
            clf.score(X_train, np.array(["bad", "good"]))
        with self.assertRaises(ValueError):
            clf.score(X_train, np.array([["bad"], ["good"], ["good"]]))


class TestRegressionTree(unittest.TestCase):
    """Tests for RegressionTree splitting, variance reduction, and prediction."""

    def test_calculate_variance(self) -> None:
        reg = RegressionTree()
        self.assertEqual(reg._calculate_variance(np.array([])), 0.0)
        self.assertEqual(reg._calculate_variance(np.array([4.0, 4.0, 4.0])), 0.0)
        self.assertAlmostEqual(reg._calculate_variance(np.array([1.0, 3.0])), 1.0)

    def test_exact_single_split_on_step_function(self) -> None:
        X = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
        y = np.array([5.0, 5.0, 5.0, 20.0, 20.0, 20.0])

        reg = RegressionTree(max_depth=1).train(X, y)
        self.assertIsNotNone(reg.tree)
        self.assertEqual(reg.tree["feature_index"], 0)
        self.assertEqual(reg.tree["threshold"], 3.0)
        self.assertAlmostEqual(reg.tree["left"]["value"], 5.0)
        self.assertAlmostEqual(reg.tree["right"]["value"], 20.0)

        preds = reg.predict(np.array([[0.5], [3.0], [3.1], [15.0]]))
        self.assertTrue(np.allclose(preds, [5.0, 5.0, 20.0, 20.0]))
        self.assertAlmostEqual(reg.score(X, y), 1.0)

    def test_max_depth_zero_predicts_global_mean(self) -> None:
        X = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = np.array([2.0, 4.0, 6.0, 8.0])

        reg = RegressionTree(max_depth=0).train(X, y)
        self.assertNotIn("feature_index", reg.tree)
        self.assertTrue(np.allclose(reg.predict(X), [5.0, 5.0, 5.0, 5.0]))
        self.assertAlmostEqual(reg.score(X, y), 0.0)

    def test_min_samples_split_stops_splitting(self) -> None:
        X = np.array([[0.0], [1.0], [10.0], [11.0]])
        y = np.array([0.0, 2.0, 10.0, 12.0])

        # With min_samples_split=5 > 4 samples, root cannot split
        reg = RegressionTree(max_depth=5, min_samples_split=5).train(X, y)
        self.assertNotIn("feature_index", reg.tree)
        self.assertTrue(np.allclose(reg.predict(X), np.full(4, 6.0)))

        # With min_samples_split=3, root splits into two nodes of size 2, which stop
        reg_depth1 = RegressionTree(max_depth=5, min_samples_split=3).train(X, y)
        self.assertIn("feature_index", reg_depth1.tree)
        self.assertNotIn("feature_index", reg_depth1.tree["left"])
        self.assertNotIn("feature_index", reg_depth1.tree["right"])
        self.assertTrue(np.allclose(reg_depth1.predict(X), [1.0, 1.0, 11.0, 11.0]))

    def test_constant_targets_and_constant_features(self) -> None:
        X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        y_const = np.array([7.0, 7.0, 7.0])

        reg = RegressionTree(max_depth=5).train(X, y_const)
        self.assertNotIn("feature_index", reg.tree)
        self.assertEqual(reg.score(X, y_const), 1.0)
        self.assertEqual(reg.score(X, np.array([8.0, 8.0, 8.0])), 0.0)

        # Identical feature rows cannot be split
        X_const = np.array([[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]])
        y_var = np.array([1.0, 2.0, 3.0])
        reg_const_x = RegressionTree(max_depth=5).train(X_const, y_var)
        self.assertNotIn("feature_index", reg_const_x.tree)
        self.assertTrue(np.allclose(reg_const_x.predict(X_const), [2.0, 2.0, 2.0]))

    def test_selects_informative_feature_over_noise(self) -> None:
        rng = np.random.default_rng(12)
        noise = rng.normal(size=(80, 2))
        signal = np.linspace(-4.0, 4.0, 80).reshape(-1, 1)
        X = np.hstack([noise, signal])
        y = np.where(signal[:, 0] <= 0.0, -10.0, 10.0)

        reg = RegressionTree(max_depth=1).train(X, y)
        self.assertEqual(reg.tree["feature_index"], 2)
        self.assertAlmostEqual(reg.score(X, y), 1.0)

    def test_nonlinear_quadratic_curve_depth_progression(self) -> None:
        X = np.linspace(-3.0, 3.0, 120).reshape(-1, 1)
        y = X[:, 0] ** 2

        shallow = RegressionTree(max_depth=1).train(X, y)
        deep = RegressionTree(max_depth=5).train(X, y)

        self.assertGreater(deep.score(X, y), shallow.score(X, y))
        self.assertGreater(deep.score(X, y), 0.98)

    def test_aliases_list_inputs_and_retraining(self) -> None:
        X_list = [[0.0, 1.0], [1.0, 1.0], [5.0, 1.0], [6.0, 1.0]]
        y_list = [1.0, 1.0, 9.0, 9.0]

        t1 = RegressionTree(max_depth=2)
        self.assertIs(t1.train(X_list, y_list), t1)
        t2 = RegressionTree(max_depth=2).train_with_data(X_list, y_list)
        t3 = RegressionTree(max_depth=2).fit(X_list, y_list)

        self.assertTrue(np.allclose(t1.predict(X_list), t2.predict(X_list)))
        self.assertTrue(np.allclose(t1.predict(X_list), t3.predict(X_list)))

        # Retrain with different feature count
        t1.train([[0.0], [10.0]], [2.0, 8.0])
        self.assertTrue(np.allclose(t1.predict([[0.0], [10.0]]), [2.0, 8.0]))
        with self.assertRaises(ValueError):
            t1.predict(X_list)


class TestClassificationTree(unittest.TestCase):
    """Tests for ClassificationTree Gini splits, probabilities, and edge cases."""

    def test_calculate_gini(self) -> None:
        clf = ClassificationTree()
        self.assertEqual(clf._calculate_gini(np.array([])), 0.0)
        self.assertEqual(clf._calculate_gini(np.array(["a", "a", "a"])), 0.0)
        self.assertAlmostEqual(clf._calculate_gini(np.array(["a", "b"])), 0.5)
        self.assertAlmostEqual(clf._calculate_gini(np.array([0, 1, 2, 3])), 0.75)

    def test_exact_single_split_and_classes_defensive_copy(self) -> None:
        X = np.array([[0.0, 1.0], [1.0, 2.0], [5.0, 1.0], [6.0, 2.0]])
        y = np.array(["bad", "bad", "good", "good"])

        clf = ClassificationTree(max_depth=1).train(X, y)
        self.assertEqual(list(clf.classes_), ["bad", "good"])
        self.assertEqual(clf.tree["feature_index"], 0)
        self.assertEqual(clf.tree["threshold"], 1.0)

        preds = clf.predict(np.array([[0.5, 9.0], [5.5, -3.0]]))
        probs = clf.predict_proba(np.array([[0.5, 9.0], [5.5, -3.0]]))
        self.assertEqual(list(preds), ["bad", "good"])
        self.assertTrue(np.allclose(probs, [[1.0, 0.0], [0.0, 1.0]]))
        self.assertEqual(clf.score(X, y), 1.0)

        # Mutate returned copy of classes_
        classes_copy = clf.classes_
        classes_copy[0] = "corrupted"
        self.assertEqual(list(clf.classes_), ["bad", "good"])

    def test_max_depth_zero_and_impure_leaf_probabilities(self) -> None:
        X = np.array([[0.0], [1.0], [2.0], [3.0]])
        y = np.array(["bad", "good", "good", "good"])

        clf = ClassificationTree(max_depth=0).train(X, y)
        self.assertNotIn("feature_index", clf.tree)

        preds = clf.predict(X)
        probs = clf.predict_proba(X)
        self.assertEqual(list(preds), ["good"] * 4)
        self.assertTrue(np.allclose(probs, np.tile([0.25, 0.75], (4, 1))))
        self.assertAlmostEqual(clf.score(X, y), 0.75)

    def test_tie_breaking_is_deterministic_by_sorted_class_order(self) -> None:
        X = np.array([[1.0], [1.0]])
        y = np.array(["zebra", "apple"])

        clf = ClassificationTree(max_depth=3).train(X, y)
        self.assertEqual(list(clf.classes_), ["apple", "zebra"])
        self.assertEqual(list(clf.predict(np.array([[1.0]]))), ["apple"])
        self.assertTrue(np.allclose(clf.predict_proba(np.array([[1.0]])), [[0.5, 0.5]]))

    def test_min_samples_split_and_single_class_dataset(self) -> None:
        X = np.array([[0.0], [1.0], [2.0]])
        y = np.array(["bad", "good", "good"])

        clf_no_split = ClassificationTree(max_depth=5, min_samples_split=4).train(X, y)
        self.assertNotIn("feature_index", clf_no_split.tree)
        self.assertEqual(list(clf_no_split.predict(X)), ["good", "good", "good"])

        clf_single = ClassificationTree(max_depth=5).train(X, np.array(["only"] * 3))
        self.assertNotIn("feature_index", clf_single.tree)
        self.assertEqual(list(clf_single.classes_), ["only"])
        self.assertTrue(np.allclose(clf_single.predict_proba(X), [[1.0], [1.0], [1.0]]))
        self.assertEqual(clf_single.score(X, np.array(["only"] * 3)), 1.0)

    def test_multiclass_clusters(self) -> None:
        rng = np.random.default_rng(7)
        centers = np.array([[0.0, 0.0], [5.0, 5.0], [-5.0, 5.0]])
        X = np.vstack([c + 0.5 * rng.normal(size=(40, 2)) for c in centers])
        y = np.array(["wheat"] * 40 + ["corn"] * 40 + ["soy"] * 40)

        idx = rng.permutation(len(y))
        X_train, X_test = X[idx[:90]], X[idx[90:]]
        y_train, y_test = y[idx[:90]], y[idx[90:]]

        clf = ClassificationTree(max_depth=4).train(X_train, y_train)
        probs = clf.predict_proba(X_test)

        self.assertEqual(list(clf.classes_), ["corn", "soy", "wheat"])
        self.assertEqual(probs.shape, (30, 3))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))
        self.assertGreater(clf.score(X_test, y_test), 0.95)

    def test_nonlinear_inner_box_boundary(self) -> None:
        """Verify CART captures non-linear enclosed regions via axis-aligned splits."""
        rng = np.random.default_rng(42)
        X = rng.uniform(-3.0, 3.0, size=(300, 2))
        inside = (np.abs(X[:, 0]) < 1.2) & (np.abs(X[:, 1]) < 1.2)
        y = np.where(inside, "good", "bad")

        X_train, X_test = X[:240], X[240:]
        y_train, y_test = y[:240], y[240:]

        clf = ClassificationTree(max_depth=4).train(X_train, y_train)
        self.assertGreater(clf.score(X_test, y_test), 0.93)

    def test_aliases_list_inputs_and_retraining(self) -> None:
        X_list = [[0, 0], [0, 1], [5, 5], [5, 6]]
        y_list = ["low", "low", "high", "high"]
        X_test = [[0.2, 0.5], [4.8, 5.2]]

        c1 = ClassificationTree(max_depth=2)
        self.assertIs(c1.train(X_list, y_list), c1)
        c2 = ClassificationTree(max_depth=2).train_with_data(X_list, y_list)
        c3 = ClassificationTree(max_depth=2).fit(X_list, y_list)

        self.assertTrue(np.array_equal(c1.predict(X_test), c2.predict(X_test)))
        self.assertTrue(np.allclose(c1.predict_proba(X_test), c3.predict_proba(X_test)))

        # Retrain with new feature width and class labels
        c1.train([[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]], ["x", "y"])
        self.assertEqual(list(c1.classes_), ["x", "y"])
        self.assertEqual(
            list(c1.predict([[0.0, 0.0, 0.0], [4.9, 5.0, 5.0]])), ["x", "y"]
        )
        with self.assertRaises(ValueError):
            c1.predict(X_test)


if __name__ == "__main__":
    unittest.main(verbosity=2)
