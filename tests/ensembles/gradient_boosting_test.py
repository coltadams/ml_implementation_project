"""Unit and integration tests for GradientBoostingRegressor and GradientBoostingClassifier."""

from __future__ import annotations

import unittest

import numpy as np

from my_package.ensembles.gradient_boosting_ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    SquaredErrorGradientBoostingRegressor,
    _BoostedRegressionTree,
)

try:
    from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
    from sklearn.ensemble import (
        GradientBoostingClassifier as SklearnGradientBoostingClassifier,
    )
    from sklearn.ensemble import (
        GradientBoostingRegressor as SklearnGradientBoostingRegressor,
    )
    from sklearn.model_selection import train_test_split

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class TestGradientBoostingValidation(unittest.TestCase):
    """Tests for hyperparameter validation, input guards, and error handling."""

    def test_regressor_init_defaults_and_valid_hyperparameters(self) -> None:
        self.assertIs(SquaredErrorGradientBoostingRegressor, GradientBoostingRegressor)

        reg_default = GradientBoostingRegressor()
        self.assertEqual(reg_default.n_estimators, 100)
        self.assertEqual(reg_default.learning_rate, 0.1)
        self.assertEqual(reg_default.max_depth, 3)
        self.assertEqual(reg_default.min_samples_split, 2)
        self.assertEqual(reg_default.min_samples_leaf, 1)
        self.assertEqual(reg_default.subsample, 1.0)
        self.assertIsNone(reg_default.validation_fraction)
        self.assertIsNone(reg_default.n_iter_no_change)
        self.assertEqual(reg_default.tol, 1e-4)
        self.assertIsNone(reg_default.random_state)
        self.assertEqual(reg_default.estimators_, [])
        self.assertEqual(reg_default.trees, [])
        self.assertIsNone(reg_default.init_prediction_)
        self.assertIsNone(reg_default.training_loss_)

        reg_custom = GradientBoostingRegressor(
            n_estimators=np.int64(25),
            learning_rate=np.float64(0.05),
            max_depth=np.int64(2),
            min_samples_split=np.int64(6),
            min_samples_leaf=np.int64(3),
            subsample=np.float64(0.8),
            validation_fraction=np.float64(0.2),
            n_iter_no_change=np.int64(5),
            tol=np.float64(1e-3),
            random_state=np.int64(42),
        )
        self.assertEqual(reg_custom.n_estimators, 25)
        self.assertAlmostEqual(reg_custom.learning_rate, 0.05)
        self.assertEqual(reg_custom.max_depth, 2)
        self.assertEqual(reg_custom.min_samples_split, 6)
        self.assertEqual(reg_custom.min_samples_leaf, 3)
        self.assertAlmostEqual(reg_custom.subsample, 0.8)
        self.assertAlmostEqual(reg_custom.validation_fraction, 0.2)
        self.assertEqual(reg_custom.n_iter_no_change, 5)
        self.assertAlmostEqual(reg_custom.tol, 1e-3)
        self.assertEqual(reg_custom.random_state, 42)
        for attr in (
            reg_custom.n_estimators,
            reg_custom.max_depth,
            reg_custom.min_samples_split,
            reg_custom.min_samples_leaf,
            reg_custom.n_iter_no_change,
            reg_custom.random_state,
        ):
            self.assertIsInstance(attr, int)

    def test_classifier_init_defaults_and_valid_hyperparameters(self) -> None:
        clf = GradientBoostingClassifier()
        self.assertEqual(clf.n_estimators, 100)
        self.assertEqual(clf.learning_rate, 0.1)
        self.assertEqual(clf.max_depth, 3)
        self.assertEqual(clf.min_samples_split, 2)
        self.assertEqual(clf.min_samples_leaf, 1)
        self.assertEqual(clf.l2_regularization, 1e-6)
        self.assertEqual(clf.subsample, 1.0)
        self.assertIsNone(clf.validation_fraction)
        self.assertIsNone(clf.n_iter_no_change)
        self.assertEqual(clf.tol, 1e-4)
        self.assertIsNone(clf.random_state)
        self.assertIsNone(clf.classes_)

    def test_invalid_hyperparameter_values_raise_value_error(self) -> None:
        bad_values_common = [
            {"n_estimators": 0},
            {"n_estimators": -5},
            {"n_estimators": None},
            {"learning_rate": 0.0},
            {"learning_rate": -0.1},
            {"learning_rate": 1.1},
            {"learning_rate": np.nan},
            {"learning_rate": None},
            {"max_depth": -1},
            {"min_samples_split": 1},
            {"min_samples_split": 0},
            {"min_samples_leaf": 0},
            {"min_samples_leaf": -2},
            {"subsample": 0.0},
            {"subsample": -0.5},
            {"subsample": 1.2},
            {"validation_fraction": 0.0},
            {"validation_fraction": 1.0},
            {"validation_fraction": -0.1},
            {"n_iter_no_change": 0},
            {"n_iter_no_change": -3},
            {"tol": -1e-4},
            {"tol": np.inf},
            {"random_state": True},
            {"random_state": 1.5},
            {"random_state": "42"},
        ]

        for kwargs in bad_values_common:
            with (
                self.subTest(model="regressor", kwargs=kwargs),
                self.assertRaises(ValueError),
            ):
                GradientBoostingRegressor(**kwargs)
            with (
                self.subTest(model="classifier", kwargs=kwargs),
                self.assertRaises(ValueError),
            ):
                GradientBoostingClassifier(**kwargs)

        for bad_l2 in (-1.0, np.nan, np.inf, None):
            with (
                self.subTest(l2_regularization=bad_l2),
                self.assertRaises(ValueError),
            ):
                GradientBoostingClassifier(l2_regularization=bad_l2)

    def test_invalid_hyperparameter_types_raise_type_error(self) -> None:
        bad_types_common = [
            {"n_estimators": True},
            {"n_estimators": 2.5},
            {"n_estimators": "10"},
            {"learning_rate": True},
            {"learning_rate": "0.1"},
            {"max_depth": False},
            {"max_depth": 1.5},
            {"min_samples_split": True},
            {"min_samples_split": 2.5},
            {"min_samples_leaf": False},
            {"min_samples_leaf": 1.5},
            {"subsample": True},
            {"subsample": "0.8"},
            {"validation_fraction": False},
            {"validation_fraction": "0.2"},
            {"n_iter_no_change": True},
            {"n_iter_no_change": 3.5},
            {"tol": True},
            {"tol": "1e-4"},
        ]

        for kwargs in bad_types_common:
            with (
                self.subTest(model="regressor", kwargs=kwargs),
                self.assertRaises(TypeError),
            ):
                GradientBoostingRegressor(**kwargs)
            with (
                self.subTest(model="classifier", kwargs=kwargs),
                self.assertRaises(TypeError),
            ):
                GradientBoostingClassifier(**kwargs)

        for bad_l2 in (True, False, "0.1"):
            with (
                self.subTest(l2_regularization=bad_l2),
                self.assertRaises(TypeError),
            ):
                GradientBoostingClassifier(l2_regularization=bad_l2)

    def test_untrained_models_fail_before_fit(self) -> None:
        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        y_reg = np.array([1.0, 2.0])
        y_clf = np.array([0, 1])

        tree = _BoostedRegressionTree()
        with self.assertRaises(ValueError):
            tree.predict(X)

        reg = GradientBoostingRegressor()
        with self.assertRaises(ValueError):
            reg.predict(X)
        with self.assertRaises(ValueError):
            list(reg.staged_predict(X))
        with self.assertRaises(ValueError):
            reg.score(X, y_reg)

        clf = GradientBoostingClassifier()
        with self.assertRaises(ValueError):
            clf.decision_function(X)
        with self.assertRaises(ValueError):
            clf.predict_proba(X)
        with self.assertRaises(ValueError):
            list(clf.staged_predict_proba(X))
        with self.assertRaises(ValueError):
            clf.predict(X)
        with self.assertRaises(ValueError):
            clf.score(X, y_clf)

    def test_invalid_training_inputs(self) -> None:
        reg = GradientBoostingRegressor(n_estimators=5, random_state=0)
        clf = GradientBoostingClassifier(n_estimators=5, random_state=0)

        # Bad X shapes, emptiness, non-finite, or non-numeric
        bad_X_cases = [
            (np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 2.0])),
            (np.empty((0, 2)), np.empty((0,))),
            (np.empty((2, 0)), np.array([0.0, 1.0])),
            (np.array([[1.0, np.nan], [2.0, 3.0]]), np.array([0.0, 1.0])),
            (np.array([[1.0, np.inf], [2.0, 3.0]]), np.array([0.0, 1.0])),
            (np.array([["a", "b"], ["c", "d"]]), np.array([0.0, 1.0])),
        ]
        for X_bad, y_ok in bad_X_cases:
            with self.subTest(X_shape=getattr(X_bad, "shape", None)):
                with self.assertRaises(ValueError):
                    reg.fit(X_bad, y_ok)
                with self.assertRaises(ValueError):
                    clf.fit(X_bad, y_ok)

        # Mismatched or invalid y
        X_ok = np.array([[1.0, 2.0], [3.0, 4.0]])
        with self.assertRaises(ValueError):
            reg.fit(X_ok, np.array([1.0]))
        with self.assertRaises(ValueError):
            reg.fit(X_ok, np.array([[1.0], [2.0]]))
        with self.assertRaises(ValueError):
            reg.fit(X_ok, np.array([1.0, np.nan]))
        with self.assertRaises(ValueError):
            reg.fit(X_ok, np.array(["bad", "target"]))

        with self.assertRaises(ValueError):
            clf.fit(X_ok, np.array([0]))
        with self.assertRaises(ValueError):
            clf.fit(X_ok, np.array([[0], [1]]))
        # Classifier requires at least 2 distinct classes
        with self.assertRaises(ValueError):
            clf.fit(X_ok, np.array(["only", "only"]))

        # Too few rows for internal validation split
        reg_val = GradientBoostingRegressor(
            n_estimators=5, validation_fraction=0.5, random_state=0
        )
        with self.assertRaises(ValueError):
            reg_val.fit(X_ok, np.array([1.0, 2.0]))

        clf_val = GradientBoostingClassifier(
            n_estimators=5, validation_fraction=0.5, random_state=0
        )
        with self.assertRaises(ValueError):
            clf_val.fit(X_ok, np.array([0, 1]))

    def test_feature_count_validation_and_predict_guards(self) -> None:
        X = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
        y_reg = np.array([1.0, 2.0, 3.0, 4.0])
        y_clf = np.array([0, 0, 1, 1])

        reg = GradientBoostingRegressor(n_estimators=5, random_state=0).fit(X, y_reg)
        clf = GradientBoostingClassifier(n_estimators=5, random_state=0).fit(X, y_clf)

        for bad_X in (
            np.array([[0.0, 1.0, 2.0]]),
            np.array([[0.0]]),
            np.array([0.0, 1.0]),
            np.array([[np.nan, 1.0]]),
        ):
            with self.subTest(bad_X_shape=bad_X.shape):
                with self.assertRaises(ValueError):
                    reg.predict(bad_X)
                with self.assertRaises(ValueError):
                    list(reg.staged_predict(bad_X))
                with self.assertRaises(ValueError):
                    clf.predict(bad_X)
                with self.assertRaises(ValueError):
                    clf.predict_proba(bad_X)
                with self.assertRaises(ValueError):
                    list(clf.staged_predict_proba(bad_X))

        with self.assertRaises(ValueError):
            reg.score(X, np.array([1.0, 2.0]))
        with self.assertRaises(ValueError):
            clf.score(X, np.array([0, 1]))

    def test_classifier_classes_property_returns_defensive_copy(self) -> None:
        X = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
        y = np.array(["wheat", "corn", "soy"])
        clf = GradientBoostingClassifier(n_estimators=3, random_state=0).fit(X, y)

        classes_view = clf.classes_
        self.assertIsNotNone(classes_view)
        assert classes_view is not None
        np.testing.assert_array_equal(classes_view, np.array(["corn", "soy", "wheat"]))

        classes_view[0] = "mutated"
        np.testing.assert_array_equal(clf.classes_, np.array(["corn", "soy", "wheat"]))


class TestGradientBoostingRegressorMechanics(unittest.TestCase):
    """Tests for stagewise math, hand-computable stages, stopping, and edge cases."""

    def test_hand_computable_initial_constant_and_first_two_stages(self) -> None:
        X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]])
        y = np.array([10.0, 12.0, 11.0, 30.0, 32.0, 31.0])
        lr = 0.2

        model = SquaredErrorGradientBoostingRegressor(
            n_estimators=2,
            learning_rate=lr,
            max_depth=1,
            min_samples_leaf=2,
        ).fit(X, y)

        # Stage 0: F_0 = mean(y) = 21.0
        self.assertAlmostEqual(model.init_prediction_, 21.0)

        # Stage 1 residuals: [-11, -9, -10, +9, +11, +10]
        # Optimal split separates x <= 3.5 (mean residual -10) and x > 3.5 (+10)
        expected_f1 = np.array([19.0, 19.0, 19.0, 23.0, 23.0, 23.0])

        # Stage 2 residuals: [-9, -7, -8, +7, +9, +8] -> means -8 and +8
        expected_f2 = expected_f1 + lr * np.array([-8.0, -8.0, -8.0, 8.0, 8.0, 8.0])

        staged = list(model.staged_predict(X))
        self.assertEqual(len(staged), 2)
        np.testing.assert_allclose(staged[0], expected_f1)
        np.testing.assert_allclose(staged[1], expected_f2)
        np.testing.assert_allclose(model.predict(X), expected_f2)

        expected_mse_1 = float(np.mean((y - expected_f1) ** 2))
        expected_mse_2 = float(np.mean((y - expected_f2) ** 2))
        np.testing.assert_allclose(
            model.training_loss_, np.array([expected_mse_1, expected_mse_2])
        )

    def test_monotone_training_loss_decrease_and_staged_predict_contract(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.uniform(-3.0, 3.0, size=(80, 2))
        y = 2.0 * X[:, 0] ** 2 - 1.5 * X[:, 1] + rng.normal(0.0, 0.3, size=80)

        n_stages = 30
        model = GradientBoostingRegressor(
            n_estimators=n_stages,
            learning_rate=0.1,
            max_depth=2,
            min_samples_leaf=4,
        ).fit(X, y)

        self.assertEqual(len(model.estimators_), n_stages)
        self.assertEqual(len(model.trees), n_stages)
        self.assertEqual(model.n_estimators_, n_stages)
        assert model.training_loss_ is not None
        self.assertEqual(model.training_loss_.shape, (n_stages,))

        # Full-sample squared-error boosting with nu in (0, 1] has monotone non-increasing training MSE
        diffs = np.diff(model.training_loss_)
        self.assertTrue(np.all(diffs <= 1e-12))
        self.assertLess(model.training_loss_[-1], model.training_loss_[0])

        staged_preds = list(model.staged_predict(X))
        self.assertEqual(len(staged_preds), n_stages)
        np.testing.assert_allclose(staged_preds[-1], model.predict(X))

        # Each staged prediction must match the recorded training MSE
        recomputed_mses = [float(np.mean((y - pred) ** 2)) for pred in staged_preds]
        np.testing.assert_allclose(recomputed_mses, model.training_loss_)

    def test_reproducibility_and_api_aliases(self) -> None:
        rng = np.random.default_rng(15)
        X = rng.normal(size=(100, 4))
        y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + X[:, 2] * X[:, 3] + rng.normal(0, 0.2, 100)

        m1 = GradientBoostingRegressor(
            n_estimators=20,
            learning_rate=0.1,
            max_depth=2,
            subsample=0.75,
            validation_fraction=0.2,
            random_state=123,
        )
        returned = m1.train(X, y)
        self.assertIs(returned, m1)

        m2 = GradientBoostingRegressor(
            n_estimators=20,
            learning_rate=0.1,
            max_depth=2,
            subsample=0.75,
            validation_fraction=0.2,
            random_state=123,
        ).train_with_data(X, y)

        m3 = GradientBoostingRegressor(
            n_estimators=20,
            learning_rate=0.1,
            max_depth=2,
            subsample=0.75,
            validation_fraction=0.2,
            random_state=123,
        ).fit(X, y)

        np.testing.assert_allclose(m1.predict(X), m2.predict(X))
        np.testing.assert_allclose(m1.predict(X), m3.predict(X))
        np.testing.assert_allclose(m1.training_loss_, m2.training_loss_)
        np.testing.assert_allclose(m1.validation_loss_, m3.validation_loss_)

    def test_early_stopping_inside_training_boundary(self) -> None:
        rng = np.random.default_rng(99)
        X = rng.normal(size=(150, 5))
        y = np.sin(X[:, 0]) + 0.5 * X[:, 1] + rng.normal(0.0, 0.8, size=150)

        model = GradientBoostingRegressor(
            n_estimators=250,
            learning_rate=0.2,
            max_depth=4,
            min_samples_leaf=2,
            validation_fraction=0.25,
            n_iter_no_change=8,
            tol=1e-3,
            random_state=438,
        ).fit(X, y)

        self.assertLess(model.n_estimators_, 250)
        self.assertEqual(len(model.estimators_), model.n_estimators_)
        assert model.validation_loss_ is not None
        assert model.training_loss_ is not None
        self.assertEqual(len(model.validation_loss_), model.n_estimators_)
        self.assertEqual(len(model.training_loss_), model.n_estimators_)
        # Truncated to best validation stage, so final stored validation loss is the minimum
        self.assertAlmostEqual(
            float(model.validation_loss_[-1]), float(np.min(model.validation_loss_))
        )

    def test_feature_importances_identify_signal_features(self) -> None:
        rng = np.random.default_rng(31)
        X = rng.normal(size=(120, 4))
        # Only feature 0 and feature 2 drive y; features 1 and 3 are pure noise
        y = 5.0 * X[:, 0] + 3.0 * np.where(X[:, 2] > 0, 1.0, -1.0)

        model = GradientBoostingRegressor(
            n_estimators=30, learning_rate=0.1, max_depth=2, min_samples_leaf=5
        ).fit(X, y)

        assert model.feature_importances_ is not None
        self.assertEqual(model.feature_importances_.shape, (4,))
        self.assertTrue(np.all(model.feature_importances_ >= 0.0))
        self.assertAlmostEqual(float(np.sum(model.feature_importances_)), 1.0)
        signal_importance = (
            model.feature_importances_[0] + model.feature_importances_[2]
        )
        noise_importance = model.feature_importances_[1] + model.feature_importances_[3]
        self.assertGreater(signal_importance, 0.90)
        self.assertLess(noise_importance, 0.10)

    def test_edge_cases_constant_target_constant_features_depth_zero_and_retrain(
        self,
    ) -> None:
        # Constant target -> perfect score and zero feature importances
        X = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
        y_const = np.full(4, 7.5)
        reg_const_y = GradientBoostingRegressor(n_estimators=5, max_depth=2).fit(
            X, y_const
        )
        np.testing.assert_allclose(reg_const_y.predict(X), y_const)
        self.assertEqual(reg_const_y.score(X, y_const), 1.0)
        assert reg_const_y.feature_importances_ is not None
        np.testing.assert_allclose(reg_const_y.feature_importances_, np.zeros(2))

        # Constant features -> cannot split, stays at mean
        X_const = np.ones((8, 3))
        y_var = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        reg_const_x = GradientBoostingRegressor(n_estimators=5, max_depth=3).fit(
            X_const, y_var
        )
        np.testing.assert_allclose(
            reg_const_x.predict(X_const), np.full(8, np.mean(y_var))
        )

        # max_depth=0 -> every tree is a single leaf node
        reg_d0 = GradientBoostingRegressor(n_estimators=4, max_depth=0).fit(
            X, y_var[:4]
        )
        for tree in reg_d0.estimators_:
            self.assertIsInstance(tree.tree, dict)
            self.assertIn("value", tree.tree)

        # Retraining on different feature count updates _n_features cleanly
        reg_retrain = GradientBoostingRegressor(n_estimators=5, max_depth=2).fit(
            X, y_var[:4]
        )
        X_three = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0]])
        reg_retrain.fit(X_three, np.array([10.0, 20.0, 30.0]))
        self.assertEqual(reg_retrain.predict([[2.0, 3.0, 4.0]]).shape, (1,))

    def test_accepts_python_lists_and_single_row_prediction(self) -> None:
        X_list = [[1.0, 0.0], [2.0, 0.0], [3.0, 1.0], [4.0, 1.0]]
        y_list = [10.0, 20.0, 30.0, 40.0]

        reg = GradientBoostingRegressor(n_estimators=10, learning_rate=0.2, max_depth=2)
        reg.fit(X_list, y_list)
        pred_one = reg.predict([[4.0, 1.0]])
        self.assertEqual(pred_one.shape, (1,))
        self.assertGreater(pred_one[0], 30.0)


class TestGradientBoostingRegressorIntegration(unittest.TestCase):
    """Integration benchmarks and comparison with scikit-learn reference."""

    def test_nonlinear_regression_outperforms_baseline_and_single_stump(self) -> None:
        rng = np.random.default_rng(42)
        X = rng.uniform(-3.0, 3.0, size=(240, 3))
        y = (
            4.0 * np.sin(X[:, 0])
            + 1.5 * X[:, 1] ** 2
            - 2.0 * X[:, 2]
            + rng.normal(0.0, 0.4, size=240)
        )
        X_train, X_test = X[:180], X[180:]
        y_train, y_test = y[:180], y[180:]

        stump = GradientBoostingRegressor(
            n_estimators=1, learning_rate=1.0, max_depth=1
        ).fit(X_train, y_train)
        boosted = GradientBoostingRegressor(
            n_estimators=80, learning_rate=0.1, max_depth=3, min_samples_leaf=4
        ).fit(X_train, y_train)

        stump_r2 = stump.score(X_test, y_test)
        boosted_r2 = boosted.score(X_test, y_test)
        self.assertGreater(boosted_r2, 0.90)
        self.assertGreater(boosted_r2, stump_r2 + 0.30)

    @unittest.skipUnless(HAS_SKLEARN, "scikit-learn not installed")
    def test_matches_sklearn_gradient_boosting_regressor_on_diabetes(self) -> None:
        X, y = load_diabetes(return_X_y=True)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=438
        )

        ours = SquaredErrorGradientBoostingRegressor(
            n_estimators=80, learning_rate=0.05, max_depth=2, min_samples_leaf=8
        ).fit(X_train, y_train)
        reference = SklearnGradientBoostingRegressor(
            n_estimators=80,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=8,
            random_state=438,
        ).fit(X_train, y_train)

        np.testing.assert_allclose(
            ours.predict(X_test), reference.predict(X_test), rtol=1e-5, atol=1e-5
        )
        self.assertAlmostEqual(
            ours.score(X_test, y_test), reference.score(X_test, y_test), places=6
        )


class TestGradientBoostingClassifier(unittest.TestCase):
    """Unit and integration tests for binary and multiclass log-loss boosting."""

    def test_binary_initial_logit_loss_decrease_and_staged_proba(self) -> None:
        rng = np.random.default_rng(12)
        X0 = rng.normal(loc=-2.5, scale=0.8, size=(45, 3))
        X1 = rng.normal(loc=2.5, scale=0.8, size=(75, 3))
        X = np.vstack([X0, X1])
        y = np.array(["neg"] * 45 + ["pos"] * 75)

        perm = rng.permutation(len(y))
        X_train, X_test = X[perm[:90]], X[perm[90:]]
        y_train, y_test = y[perm[:90]], y[perm[90:]]

        clf = GradientBoostingClassifier(
            n_estimators=25, learning_rate=0.1, max_depth=2, min_samples_leaf=4
        ).train_with_data(X_train, y_train)

        # Verify initial log-odds F_0 = log(p / (1 - p))
        p_pos = float(np.mean(y_train == "pos"))
        expected_logit = np.log(p_pos / (1.0 - p_pos))
        assert clf.init_logits_ is not None
        self.assertAlmostEqual(float(clf.init_logits_[0]), expected_logit, places=6)

        assert clf.training_loss_ is not None
        self.assertEqual(len(clf.training_loss_), 25)
        self.assertLess(clf.training_loss_[-1], clf.training_loss_[0])

        staged = list(clf.staged_predict_proba(X_test))
        self.assertEqual(len(staged), 25)
        probs = clf.predict_proba(X_test)
        preds = clf.predict(X_test)
        logits = clf.decision_function(X_test)

        np.testing.assert_allclose(staged[-1], probs)
        self.assertEqual(probs.shape, (len(X_test), 2))
        self.assertEqual(logits.shape, (len(X_test),))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(X_test)))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))
        assert clf.classes_ is not None
        np.testing.assert_array_equal(clf.classes_[np.argmax(probs, axis=1)], preds)
        self.assertGreaterEqual(clf.score(X_test, y_test), 0.95)

    def test_multiclass_classification_and_probability_alignment(self) -> None:
        rng = np.random.default_rng(55)
        centers = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [4.5, 4.5, -4.5, 2.0],
                [-4.5, 4.0, 4.5, -3.0],
            ]
        )
        X = np.vstack([c + 0.8 * rng.normal(size=(40, 4)) for c in centers])
        y = np.array(["wheat"] * 40 + ["corn"] * 40 + ["soy"] * 40)

        perm = rng.permutation(len(y))
        X_train, X_test = X[perm[:90]], X[perm[90:]]
        y_train, y_test = y[perm[:90]], y[perm[90:]]

        clf = GradientBoostingClassifier(
            n_estimators=25, learning_rate=0.1, max_depth=2, min_samples_leaf=3
        ).fit(X_train, y_train)

        probs = clf.predict_proba(X_test)
        preds = clf.predict(X_test)
        logits = clf.decision_function(X_test)
        staged = list(clf.staged_predict_proba(X_test))

        self.assertEqual(probs.shape, (len(X_test), 3))
        self.assertEqual(logits.shape, (len(X_test), 3))
        self.assertEqual(len(staged), 25)
        np.testing.assert_allclose(staged[-1], probs)
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(X_test)))
        assert clf.classes_ is not None
        np.testing.assert_array_equal(clf.classes_, np.array(["corn", "soy", "wheat"]))
        np.testing.assert_array_equal(clf.classes_[np.argmax(probs, axis=1)], preds)
        assert clf.training_loss_ is not None
        self.assertLess(clf.training_loss_[-1], clf.training_loss_[0])
        self.assertGreaterEqual(clf.score(X_test, y_test), 0.95)

    def test_classifier_reproducibility_and_early_stopping(self) -> None:
        rng = np.random.default_rng(77)
        X = rng.normal(size=(160, 4))
        y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(0.0, 0.9, size=160) > 0).astype(int)

        clf1 = GradientBoostingClassifier(
            n_estimators=120,
            learning_rate=0.2,
            max_depth=3,
            subsample=0.8,
            validation_fraction=0.25,
            n_iter_no_change=6,
            tol=1e-3,
            random_state=438,
        ).fit(X, y)

        clf2 = GradientBoostingClassifier(
            n_estimators=120,
            learning_rate=0.2,
            max_depth=3,
            subsample=0.8,
            validation_fraction=0.25,
            n_iter_no_change=6,
            tol=1e-3,
            random_state=438,
        ).fit(X, y)

        np.testing.assert_allclose(clf1.predict_proba(X), clf2.predict_proba(X))
        self.assertLess(clf1.n_estimators_, 120)
        assert clf1.validation_loss_ is not None
        self.assertEqual(len(clf1.validation_loss_), clf1.n_estimators_)
        self.assertAlmostEqual(
            float(clf1.validation_loss_[-1]), float(np.min(clf1.validation_loss_))
        )

    @unittest.skipUnless(HAS_SKLEARN, "scikit-learn not installed")
    def test_matches_sklearn_performance_on_breast_cancer_and_wine(self) -> None:
        # Binary benchmark: Breast Cancer
        Xc, yc = load_breast_cancer(return_X_y=True)
        Xc_train, Xc_test, yc_train, yc_test = train_test_split(
            Xc, yc, test_size=0.25, stratify=yc, random_state=438
        )
        ours_bin = GradientBoostingClassifier(
            n_estimators=50, learning_rate=0.1, max_depth=2, min_samples_leaf=5
        ).fit(Xc_train, yc_train)
        ref_bin = SklearnGradientBoostingClassifier(
            n_estimators=50,
            learning_rate=0.1,
            max_depth=2,
            min_samples_leaf=5,
            random_state=438,
        ).fit(Xc_train, yc_train)
        self.assertGreaterEqual(ours_bin.score(Xc_test, yc_test), 0.92)
        self.assertLessEqual(
            abs(ours_bin.score(Xc_test, yc_test) - ref_bin.score(Xc_test, yc_test)),
            0.03,
        )

        # Multiclass benchmark: Wine
        Xw, yw = load_wine(return_X_y=True)
        Xw_train, Xw_test, yw_train, yw_test = train_test_split(
            Xw, yw, test_size=0.25, stratify=yw, random_state=438
        )
        ours_mc = GradientBoostingClassifier(
            n_estimators=40, learning_rate=0.1, max_depth=2, min_samples_leaf=3
        ).fit(Xw_train, yw_train)
        ref_mc = SklearnGradientBoostingClassifier(
            n_estimators=40,
            learning_rate=0.1,
            max_depth=2,
            min_samples_leaf=3,
            random_state=438,
        ).fit(Xw_train, yw_train)
        self.assertGreaterEqual(ours_mc.score(Xw_test, yw_test), 0.90)
        self.assertLessEqual(
            abs(ours_mc.score(Xw_test, yw_test) - ref_mc.score(Xw_test, yw_test)),
            0.05,
        )


if __name__ == "__main__":
    unittest.main()
