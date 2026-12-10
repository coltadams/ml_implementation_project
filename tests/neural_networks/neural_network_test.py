"""Unit and integration tests for NeuralNetwork and nn_helpers."""

from __future__ import annotations

import unittest

import numpy as np

try:
    from my_package.neural_networks.neural_network import NeuralNetwork
    from my_package.neural_networks.nn_helpers import (
        binary_cross_entropy_loss,
        categorical_cross_entropy_loss,
        get_activation,
        half_mse_loss,
        initialize_layer_parameters,
        relu,
        relu_derivative,
        sigmoid,
        sigmoid_derivative,
        softmax,
        tanh,
        tanh_derivative,
        validate_feature_matrix,
        validate_hidden_layers,
        validate_non_negative_float,
        validate_open_unit_interval,
        validate_positive_float,
        validate_positive_int,
        validate_targets,
    )
except ImportError:
    from neural_network import NeuralNetwork
    from nn_helpers import (
        binary_cross_entropy_loss,
        categorical_cross_entropy_loss,
        get_activation,
        half_mse_loss,
        initialize_layer_parameters,
        relu,
        relu_derivative,
        sigmoid,
        sigmoid_derivative,
        softmax,
        tanh,
        tanh_derivative,
        validate_feature_matrix,
        validate_hidden_layers,
        validate_non_negative_float,
        validate_open_unit_interval,
        validate_positive_float,
        validate_positive_int,
        validate_targets,
    )


class TestNNHelpers(unittest.TestCase):
    """Tests for validation utilities, activations, losses, and initialization."""

    def test_validate_positive_int(self) -> None:
        self.assertEqual(validate_positive_int(10, "epochs"), 10)
        self.assertEqual(validate_positive_int(np.int64(5), "epochs"), 5)

        for invalid in (True, False, 0, -3, 2.5, "10", None):
            with self.assertRaises(ValueError):
                validate_positive_int(invalid, "epochs")

    def test_validate_positive_float(self) -> None:
        self.assertAlmostEqual(validate_positive_float(0.05, "learning_rate"), 0.05)
        self.assertAlmostEqual(validate_positive_float(2, "learning_rate"), 2.0)

        for invalid in (True, False, 0.0, -0.01, np.nan, np.inf, -np.inf, "0.1", None):
            with self.assertRaises(ValueError):
                validate_positive_float(invalid, "learning_rate")

    def test_validate_non_negative_float(self) -> None:
        self.assertEqual(validate_non_negative_float(0.0, "l2_reg"), 0.0)
        self.assertAlmostEqual(validate_non_negative_float(0.1, "l2_reg"), 0.1)

        for invalid in (True, False, -1e-6, np.nan, np.inf, "0"):
            with self.assertRaises(ValueError):
                validate_non_negative_float(invalid, "l2_reg")

    def test_validate_open_unit_interval(self) -> None:
        self.assertAlmostEqual(validate_open_unit_interval(0.02, "threshold"), 0.02)
        self.assertAlmostEqual(validate_open_unit_interval(0.5, "threshold"), 0.5)

        for invalid in (True, False, 0.0, 1.0, -0.1, 1.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                validate_open_unit_interval(invalid, "threshold")

    def test_validate_hidden_layers(self) -> None:
        self.assertEqual(validate_hidden_layers(()), ())
        self.assertEqual(validate_hidden_layers([]), ())
        self.assertEqual(validate_hidden_layers([16, 8]), (16, 8))
        self.assertEqual(validate_hidden_layers((np.int64(4), 2)), (4, 2))

        # Wrong container types -> TypeError
        for invalid_container in ("16", b"16", 16):
            with self.assertRaises(TypeError):
                validate_hidden_layers(invalid_container)

        # Invalid layer widths inside a list/tuple -> ValueError
        for invalid_widths in ((0, 8), (-4, 2), (True, 4), (4.5,)):
            with self.assertRaises(ValueError):
                validate_hidden_layers(invalid_widths)

    def test_validate_feature_matrix(self) -> None:
        X = validate_feature_matrix([[1, 2], [3, 4]], expected_features=2)
        self.assertEqual(X.shape, (2, 2))
        self.assertEqual(X.dtype, float)

        for invalid_X, expected in [
            ([1.0, 2.0], None),
            (np.empty((0, 2)), None),
            (np.empty((2, 0)), None),
            ([[1.0, np.nan], [2.0, 3.0]], None),
            ([[1.0, np.inf], [2.0, 3.0]], None),
            ([["a", "b"]], None),
            ([[1.0, 2.0]], 3),
        ]:
            with self.assertRaises(ValueError):
                validate_feature_matrix(invalid_X, expected_features=expected)

    def test_validate_targets_all_tasks(self) -> None:
        # Regression
        y_reg, classes_reg = validate_targets(
            [1.5, -2.0, 3.0], n_samples=3, task="regression"
        )
        self.assertIsNone(classes_reg)
        self.assertEqual(y_reg.shape, (3, 1))
        self.assertTrue(np.allclose(y_reg[:, 0], [1.5, -2.0, 3.0]))

        # Binary with string labels sorted alphabetically: 'n' -> 0, 'w' -> 1
        y_bin, classes_bin = validate_targets(
            ["w", "n", "w", "n"], n_samples=4, task="binary"
        )
        self.assertIsNotNone(classes_bin)
        self.assertEqual(list(classes_bin), ["n", "w"])
        self.assertEqual(y_bin.shape, (4, 1))
        self.assertTrue(np.allclose(y_bin[:, 0], [1.0, 0.0, 1.0, 0.0]))

        # Multiclass one-hot encoding
        y_mc, classes_mc = validate_targets(
            ["cat", "bird", "dog", "bird"], n_samples=4, task="multiclass"
        )
        self.assertIsNotNone(classes_mc)
        self.assertEqual(list(classes_mc), ["bird", "cat", "dog"])
        self.assertEqual(y_mc.shape, (4, 3))
        expected_onehot = np.array(
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
            ]
        )
        self.assertTrue(np.allclose(y_mc, expected_onehot))

        # Invalid targets
        invalid_calls = [
            ([1.0, 2.0], 3, "regression"),
            ([1.0, np.nan], 2, "regression"),
            (["only_one", "only_one"], 2, "binary"),
            (["a", "b", "c"], 3, "binary"),
            (["a", "a"], 2, "multiclass"),
            (np.array(["a", None], dtype=object), 2, "binary"),
            ([0, 1], 2, "unknown"),
        ]
        for y_bad, n, task in invalid_calls:
            with self.assertRaises(ValueError):
                validate_targets(y_bad, n_samples=n, task=task)

    def test_activations_and_derivatives(self) -> None:
        z = np.array([[-2.0, 0.0, 3.0]])

        self.assertTrue(np.allclose(relu(z), [[0.0, 0.0, 3.0]]))
        self.assertTrue(np.allclose(relu_derivative(z), [[0.0, 0.0, 1.0]]))

        self.assertTrue(np.allclose(tanh(z), np.tanh(z)))
        self.assertTrue(np.allclose(tanh_derivative(z), 1.0 - np.tanh(z) ** 2))

        s = sigmoid(z)
        self.assertTrue(np.allclose(s, 1.0 / (1.0 + np.exp(-z))))
        self.assertTrue(np.allclose(sigmoid_derivative(z), s * (1.0 - s)))

        # Numerical stability on extreme logits
        extreme = np.array([[-1000.0, 1000.0]])
        s_ext = sigmoid(extreme)
        self.assertTrue(np.isfinite(s_ext).all())
        self.assertTrue(np.allclose(s_ext, [[0.0, 1.0]]))

        sm = softmax(np.array([[1000.0, 1001.0, 1002.0]]))
        self.assertTrue(np.isfinite(sm).all())
        self.assertAlmostEqual(float(sm.sum()), 1.0)

        for name in ("relu", "tanh", "sigmoid"):
            fn, dfn = get_activation(name)
            self.assertTrue(callable(fn) and callable(dfn))
        with self.assertRaises(ValueError):
            get_activation("leaky_relu")

    def test_loss_functions_and_parameter_init(self) -> None:
        y_true = np.array([[1.0], [0.0]])
        y_pred = np.array([[2.0], [1.0]])
        # Half-MSE: mean([(2-1)^2, (1-0)^2]) / 2 = 0.5
        self.assertAlmostEqual(half_mse_loss(y_true, y_pred), 0.5)

        # BCE at extreme probabilities remains finite
        bce = binary_cross_entropy_loss(y_true, np.array([[1.0], [0.0]]))
        self.assertTrue(np.isfinite(bce))
        self.assertLess(bce, 1e-10)

        # Categorical cross-entropy
        y_oh = np.array([[1.0, 0.0], [0.0, 1.0]])
        y_prob = np.array([[0.8, 0.2], [0.1, 0.9]])
        expected_cce = -0.5 * (np.log(0.8) + np.log(0.9))
        self.assertAlmostEqual(
            categorical_cross_entropy_loss(y_oh, y_prob), expected_cce
        )

        rng = np.random.default_rng(123)
        weights, biases = initialize_layer_parameters([5, 10, 4, 1], "relu", rng)
        self.assertEqual([w.shape for w in weights], [(5, 10), (10, 4), (4, 1)])
        self.assertEqual([b.shape for b in biases], [(1, 10), (1, 4), (1, 1)])
        self.assertTrue(all(np.all(b == 0.0) for b in biases))


class TestNeuralNetwork(unittest.TestCase):
    """Tests for NeuralNetwork training, gradients, predictions, and edge cases."""

    def test_init_validation_and_defaults(self) -> None:
        nn = NeuralNetwork()
        self.assertEqual(nn.weights, [])
        self.assertEqual(nn.biases, [])
        self.assertEqual(nn.error_hist, [])
        self.assertEqual(nn.loss_history_, [])
        self.assertEqual(nn.n_iter_, 0)
        self.assertIsNone(nn.classes_)

        invalid_configs = [
            {"hidden_layers": (-1, 4)},
            {"activation": "elu"},
            {"task": "ranking"},
            {"epochs": 0},
            {"epochs": True},
            {"learning_rate": 0.0},
            {"learning_rate": -0.05},
            {"l2_reg": -0.1},
            {"batch_size": 0},
            {"tol": -1e-5},
            {"threshold": 0.0},
            {"threshold": 1.0},
            {"random_state": True},
        ]
        for kwargs in invalid_configs:
            with self.assertRaises(ValueError):
                NeuralNetwork(**kwargs)

    def test_untrained_and_prediction_input_errors(self) -> None:
        nn = NeuralNetwork(task="binary")
        X = np.ones((4, 3))
        y = np.array(["n", "w", "n", "w"])

        with self.assertRaises(ValueError):
            nn.predict(X)
        with self.assertRaises(ValueError):
            nn.predict_proba(X)
        with self.assertRaises(ValueError):
            nn.score(X, y)

        nn.train_with_data(X, y)
        with self.assertRaises(ValueError):
            nn.predict(np.ones((4, 2)))
        with self.assertRaises(ValueError):
            nn.predict(np.ones(3))
        with self.assertRaises(ValueError):
            nn.predict(np.array([[1.0, np.nan, 0.0]]))
        with self.assertRaises(ValueError):
            nn.score(X, np.array(["n", "w"]))

        nn_reg = NeuralNetwork(task="regression", epochs=5)
        nn_reg.train_with_data(X, np.array([1.0, 2.0, 3.0, 4.0]))
        with self.assertRaises(ValueError):
            nn_reg.predict_proba(X)

    def test_defensive_property_copies(self) -> None:
        rng = np.random.default_rng(1)
        X = rng.normal(size=(20, 3))
        y = np.array(["n", "w"] * 10)
        nn = NeuralNetwork(
            hidden_layers=(6,), epochs=10, random_state=1
        ).train_with_data(X, y)

        w_copy = nn.weights
        w_copy[0][0, 0] = 9999.0
        self.assertNotEqual(nn.weights[0][0, 0], 9999.0)

        b_copy = nn.biases
        b_copy[0][0, 0] = 9999.0
        self.assertNotEqual(nn.biases[0][0, 0], 9999.0)

        hist_copy = nn.error_hist
        hist_copy.append(-1.0)
        self.assertEqual(len(nn.error_hist), 11)

        classes_copy = nn.classes_
        self.assertIsNotNone(classes_copy)
        classes_copy[0] = "mutated"
        self.assertEqual(nn.classes_[0], "n")

    def test_backpropagation_numerical_gradient_check(self) -> None:
        """Verify analytical backpropagation gradients match central finite differences."""
        rng = np.random.default_rng(17)
        X = rng.normal(size=(12, 4))

        for activation in ("relu", "tanh", "sigmoid"):
            for task in ("binary", "multiclass", "regression"):
                with self.subTest(activation=activation, task=task):
                    if task == "binary":
                        y = np.array(["n", "w"] * 6)
                    elif task == "multiclass":
                        y = np.array(["c0", "c1", "c2"] * 4)
                    else:
                        y = rng.normal(size=12)

                    nn = NeuralNetwork(
                        hidden_layers=(5, 4),
                        activation=activation,
                        task=task,
                        epochs=1,
                        learning_rate=0.01,
                        l2_reg=0.02,
                        random_state=99,
                    )
                    nn.train_with_data(X, y)
                    y_encoded, _ = validate_targets(y, X.shape[0], task)

                    _, act_deriv = get_activation(activation)
                    pre_acts, acts = nn._forward_pass(X)
                    dz = (acts[-1] - y_encoded) / X.shape[0]
                    for idx in range(len(nn._weights) - 1, -1, -1):
                        dw = acts[idx].T @ dz + nn._l2_reg * nn._weights[idx]
                        if idx == 0:
                            analytic_dw0 = dw.copy()
                        if idx > 0:
                            dz = (dz @ nn._weights[idx].T) * act_deriv(
                                pre_acts[idx - 1]
                            )

                    eps = 1e-6
                    for i in range(nn._weights[0].shape[0]):
                        for j in range(nn._weights[0].shape[1]):
                            orig = nn._weights[0][i, j]

                            nn._weights[0][i, j] = orig + eps
                            _, a_plus = nn._forward_pass(X)
                            loss_plus = nn._compute_loss(y_encoded, a_plus[-1])

                            nn._weights[0][i, j] = orig - eps
                            _, a_minus = nn._forward_pass(X)
                            loss_minus = nn._compute_loss(y_encoded, a_minus[-1])

                            nn._weights[0][i, j] = orig
                            numeric_grad = (loss_plus - loss_minus) / (2.0 * eps)
                            self.assertAlmostEqual(
                                float(analytic_dw0[i, j]), float(numeric_grad), places=7
                            )

    def test_regression_nonlinear_curve(self) -> None:
        rng = np.random.default_rng(0)
        X = np.linspace(-3.0, 3.0, 120).reshape(-1, 1)
        y = np.sin(X[:, 0]) + 0.05 * rng.normal(size=120)

        nn = NeuralNetwork(
            hidden_layers=(24, 16),
            activation="tanh",
            task="regression",
            epochs=1500,
            learning_rate=0.05,
            random_state=42,
        )
        returned = nn.train_with_data(X, y)
        self.assertIs(returned, nn)
        self.assertEqual(nn.n_iter_, 1500)
        self.assertEqual(len(nn.error_hist), 1501)
        self.assertEqual(len(nn.loss_history_), 1500)
        self.assertLess(nn.error_hist[-1], nn.error_hist[0])

        preds = nn.predict(X)
        self.assertEqual(preds.shape, (120,))
        self.assertGreater(nn.score(X, y), 0.97)

    def test_binary_classification_midband_and_threshold(self) -> None:
        """Test non-linear ring/mid-band separation and decision threshold calibration."""
        rng = np.random.default_rng(0)
        X = rng.normal(size=(300, 2))
        radius = np.linalg.norm(X, axis=1)
        y = np.where((radius > 0.7) & (radius < 1.5), "w", "n")

        nn_default = NeuralNetwork(
            hidden_layers=(24, 12),
            activation="relu",
            task="binary",
            epochs=2500,
            learning_rate=0.1,
            threshold=0.5,
            random_state=42,
        )
        nn_default.fit(X, y)

        probs = nn_default.predict_proba(X)
        self.assertEqual(probs.shape, (300, 2))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))
        self.assertEqual(list(nn_default.classes_), ["n", "w"])
        self.assertGreater(nn_default.score(X, y), 0.93)

        nn_low = NeuralNetwork(
            hidden_layers=(24, 12),
            activation="relu",
            task="binary",
            epochs=2500,
            learning_rate=0.1,
            threshold=0.15,
            random_state=42,
        ).fit(X, y)
        nn_high = NeuralNetwork(
            hidden_layers=(24, 12),
            activation="relu",
            task="binary",
            epochs=2500,
            learning_rate=0.1,
            threshold=0.85,
            random_state=42,
        ).fit(X, y)

        pos_low = int(np.sum(nn_low.predict(X) == "w"))
        pos_high = int(np.sum(nn_high.predict(X) == "w"))
        self.assertGreaterEqual(pos_low, pos_high)

    def test_multiclass_classification(self) -> None:
        rng = np.random.default_rng(7)
        centers = np.array([[0.0, 0.0], [3.0, 3.0], [-3.0, 3.0]])
        X = np.vstack([c + 0.4 * rng.normal(size=(50, 2)) for c in centers])
        y = np.array(["A"] * 50 + ["B"] * 50 + ["C"] * 50)

        nn = NeuralNetwork(
            hidden_layers=(12,),
            activation="relu",
            task="multiclass",
            epochs=800,
            learning_rate=0.05,
            random_state=42,
        ).train_with_data(X, y)

        probs = nn.predict_proba(X)
        self.assertEqual(probs.shape, (150, 3))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))
        self.assertGreater(nn.score(X, y), 0.98)

    def test_zero_hidden_layers_linear_behavior(self) -> None:
        rng = np.random.default_rng(21)
        X = rng.normal(size=(100, 3))
        y = 2.5 * X[:, 0] - 1.5 * X[:, 1] + 0.5 * X[:, 2] + 1.0

        nn = NeuralNetwork(
            hidden_layers=(),
            task="regression",
            epochs=500,
            learning_rate=0.05,
            random_state=0,
        ).train_with_data(X, y)

        self.assertEqual(len(nn.weights), 1)
        self.assertEqual(nn.weights[0].shape, (3, 1))
        self.assertGreater(nn.score(X, y), 0.999)

    def test_minibatch_early_stopping_and_reproducibility(self) -> None:
        rng = np.random.default_rng(42)
        X = rng.normal(size=(128, 4))
        y = np.where(X[:, 0] + X[:, 1] > 0, "w", "n")

        nn1 = NeuralNetwork(
            hidden_layers=(10,),
            task="binary",
            epochs=200,
            learning_rate=0.05,
            batch_size=32,
            random_state=123,
        ).train_with_data(X, y)

        nn2 = NeuralNetwork(
            hidden_layers=(10,),
            task="binary",
            epochs=200,
            learning_rate=0.05,
            batch_size=32,
            random_state=123,
        ).train_with_data(X, y)

        self.assertGreater(nn1.score(X, y), 0.95)
        self.assertTrue(np.array_equal(nn1.predict(X), nn2.predict(X)))
        self.assertTrue(np.allclose(nn1.weights[0], nn2.weights[0]))

        nn_early = NeuralNetwork(
            hidden_layers=(8,),
            task="binary",
            epochs=5000,
            learning_rate=0.1,
            tol=1e-4,
            random_state=123,
        ).train_with_data(X, y)
        self.assertLess(nn_early.n_iter_, 5000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
