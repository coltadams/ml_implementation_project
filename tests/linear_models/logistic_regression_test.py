"""Unit and integration tests for LogisticRegression and its helper utilities."""

from __future__ import annotations

import numpy as np
import pytest

from my_package.linear_models.log_reg_utils import (
    NotFittedError,
    accuracy_score,
    binary_cross_entropy,
    binary_cross_entropy_with_logits,
    sigmoid,
    validate_random_state,
)
from my_package.linear_models.logistic_regression import LogisticRegression

# ---------------------------------------------------------------------------
# 1. Core computation unit tests
# ---------------------------------------------------------------------------


def test_sigmoid_exact_values_and_symmetry() -> None:
    z = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    probs = sigmoid(z)

    assert probs.shape == z.shape
    assert np.isclose(probs[2], 0.5)
    assert np.allclose(sigmoid(-z), 1.0 - probs, atol=1e-12)


def test_sigmoid_is_numerically_stable_at_extremes() -> None:
    z = np.array([-1000.0, -500.0, 500.0, 1000.0])
    probs = sigmoid(z)

    assert np.all(np.isfinite(probs))
    assert np.allclose(probs, np.array([0.0, 0.0, 1.0, 1.0]))


def test_binary_cross_entropy_with_logits_matches_probability_form_and_is_stable() -> (
    None
):
    y_true = np.array([0.0, 1.0, 0.0, 1.0])
    logits = np.array([-1.5, 2.0, 0.25, -0.75])

    loss_logits = binary_cross_entropy_with_logits(y_true, logits)
    loss_probs = binary_cross_entropy(y_true, sigmoid(logits))
    assert np.isclose(loss_logits, loss_probs, atol=1e-12)

    # Extreme logits should never produce NaN or Inf
    extreme_logits = np.array([-1000.0, 1000.0, 1000.0, -1000.0])
    extreme_loss = binary_cross_entropy_with_logits(y_true, extreme_logits)
    assert np.isfinite(extreme_loss)
    # Sample 0 & 1 have ~0 loss; sample 2 & 3 incur loss ~1000 each -> mean = 500.0
    assert np.isclose(extreme_loss, 500.0, atol=1e-9)


def test_accuracy_score_computes_fraction_and_rejects_bad_shapes() -> None:
    assert np.isclose(accuracy_score([0, 1, 1, 0], [0, 1, 0, 0]), 0.75)

    with pytest.raises(ValueError):
        accuracy_score([0, 1], [0])
    with pytest.raises(ValueError):
        accuracy_score([], [])


def test_validate_random_state_behavior() -> None:
    gen1 = validate_random_state(42)
    gen2 = validate_random_state(42)
    assert np.array_equal(gen1.normal(size=5), gen2.normal(size=5))

    existing = np.random.default_rng(7)
    assert validate_random_state(existing) is existing
    assert isinstance(validate_random_state(None), np.random.Generator)

    with pytest.raises(TypeError):
        validate_random_state(True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Analytically verifiable examples & mathematical correctness
# ---------------------------------------------------------------------------


def test_fit_recovers_exact_closed_form_log_odds_for_zero_features() -> None:
    # With all-zero features, exact MLE is w* = [0, 0], b* = log(p / (1 - p))
    X = np.zeros((4, 2))
    y = np.array([0, 1, 1, 1])  # empirical positive rate p = 0.75
    expected_intercept = float(np.log(0.75 / 0.25))

    model = LogisticRegression(learning_rate=0.5, max_iter=2000, tol=1e-12)
    returned = model.fit(X, y)

    assert returned is model
    assert model.coef_ is not None
    assert model.intercept_ is not None
    assert np.allclose(model.coef_, np.zeros(2), atol=1e-12)
    assert np.isclose(model.intercept_, expected_intercept, atol=1e-5)
    assert np.allclose(model.predict_proba(X)[:, 1], 0.75, atol=1e-5)


def test_single_gradient_descent_step_matches_hand_calculation() -> None:
    X = np.array([[1.0, 2.0], [-1.0, 0.0]])
    y = np.array([1.0, 0.0])

    # At w0=[0, 0], b0=0: p0=[0.5, 0.5], errors=[-0.5, 0.5]
    # grad_w = (1/2) * X.T @ [-0.5, 0.5] = [-0.5, -0.5], grad_b = 0.0
    # With lr=0.5 -> w1=[0.25, 0.25], b1=0.0
    model = LogisticRegression(
        learning_rate=0.5,
        max_iter=1,
        l2_reg=0.2,
        tol=0.0,
        init="zeros",
    ).fit(X, y)

    expected_w = np.array([0.25, 0.25])
    expected_b = 0.0
    X @ expected_w + expected_b  # [0.75, -0.25]
    expected_loss = float(
        np.mean(np.log1p(np.exp(-np.array([0.75, 0.25]))))
        + 0.5 * 0.2 * np.dot(expected_w, expected_w)
    )

    assert model.coef_ is not None
    assert model.intercept_ is not None
    assert np.allclose(model.coef_, expected_w, atol=1e-12)
    assert np.isclose(model.intercept_, expected_b, atol=1e-12)
    assert len(model.loss_history_) == 1
    assert np.isclose(model.loss_history_[0], expected_loss, atol=1e-12)


def test_converged_solution_satisfies_l2_first_order_optimality() -> None:
    # At the global minimum of the strictly convex L2 objective, grad_w = 0 and grad_b = 0
    X = np.array(
        [
            [-2.0, -1.0],
            [-1.0, 0.5],
            [-0.5, -0.5],
            [0.5, 0.5],
            [1.0, -0.5],
            [2.0, 1.0],
        ]
    )
    y = np.array([0, 0, 0, 1, 1, 1])
    l2_reg = 0.1

    model = LogisticRegression(
        learning_rate=0.5,
        max_iter=5000,
        l2_reg=l2_reg,
        tol=1e-12,
    ).fit(X, y)

    assert model.coef_ is not None
    assert model.intercept_ is not None
    probs = sigmoid(X @ model.coef_ + model.intercept_)
    errors = probs - y
    grad_w = (X.T @ errors) / len(y) + l2_reg * model.coef_
    grad_b = float(np.mean(errors))

    assert np.allclose(grad_w, 0.0, atol=1e-4)
    assert np.isclose(grad_b, 0.0, atol=1e-4)


def test_full_batch_loss_history_decreases_monotonically() -> None:
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])

    model = LogisticRegression(learning_rate=0.1, max_iter=100, tol=0.0).fit(X, y)

    assert model.n_iter_ == 100
    assert len(model.loss_history_) == 100
    assert model.loss_history_[-1] < model.loss_history_[0]
    assert all(
        after <= before + 1e-12
        for before, after in zip(model.loss_history_, model.loss_history_[1:])
    )


def test_l2_regularization_shrinks_weight_norm() -> None:
    X = np.array([[-2.0, 0.5], [-1.0, -0.5], [1.0, 0.5], [2.0, -0.5]])
    y = np.array([0, 0, 1, 1])

    unreg = LogisticRegression(
        learning_rate=0.2, max_iter=500, l2_reg=0.0, tol=0.0
    ).fit(X, y)
    reg = LogisticRegression(learning_rate=0.2, max_iter=500, l2_reg=1.0, tol=0.0).fit(
        X, y
    )

    assert unreg.coef_ is not None and reg.coef_ is not None
    assert np.linalg.norm(reg.coef_) < np.linalg.norm(unreg.coef_)


# ---------------------------------------------------------------------------
# 3. Shape, output contract, and fitted-state lifecycle tests
# ---------------------------------------------------------------------------


def test_output_shapes_contracts_and_python_list_inputs() -> None:
    X_train = [[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]]
    y_train = [0, 0, 1, 1]
    X_test = [[-3.0, -3.0], [0.0, 0.0], [3.0, 3.0]]

    model = LogisticRegression(learning_rate=0.2, max_iter=300).fit(X_train, y_train)

    scores = model.decision_function(X_test)
    probs = model.predict_proba(X_test)
    preds = model.predict(X_test)
    acc = model.score(X_train, y_train)

    assert model.is_fitted_ is True
    assert model.n_features_in_ == 2
    assert scores.shape == (3,)
    assert scores.dtype == np.float64
    assert probs.shape == (3, 2)
    assert probs.dtype == np.float64
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    assert preds.shape == (3,)
    assert np.array_equal(preds[[0, 2]], np.array([0, 1]))
    assert np.isclose(acc, 1.0)


@pytest.mark.parametrize(
    ("labels", "expected_classes"),
    [
        (["cat", "cat", "dog", "dog"], np.array(["cat", "dog"])),
        ([-1, -1, 1, 1], np.array([-1, 1])),
    ],
)
def test_arbitrary_binary_labels_are_preserved(
    labels: list[object], expected_classes: np.ndarray
) -> None:
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    model = LogisticRegression(learning_rate=0.2, max_iter=300).fit(X, labels)

    assert model.classes_ is not None
    assert np.array_equal(model.classes_, expected_classes)
    preds = model.predict(X)
    assert np.array_equal(preds, np.asarray(labels))
    assert np.isclose(model.score(X, labels), 1.0)


def test_fit_intercept_false_keeps_intercept_at_zero() -> None:
    X = np.array([[-1.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 1, 1, 1])

    model = LogisticRegression(
        learning_rate=0.2,
        max_iter=200,
        fit_intercept=False,
    ).fit(X, y)

    assert model.intercept_ == 0.0


def test_custom_threshold_changes_predicted_classes() -> None:
    X = np.zeros((4, 1))
    y = np.array([0, 1, 1, 1])  # converges to P(y=1) = 0.75

    low_thresh = LogisticRegression(learning_rate=0.5, max_iter=500, threshold=0.5).fit(
        X, y
    )
    high_thresh = LogisticRegression(
        learning_rate=0.5, max_iter=500, threshold=0.9
    ).fit(X, y)

    assert np.array_equal(low_thresh.predict(X), np.array([1, 1, 1, 1]))
    assert np.array_equal(high_thresh.predict(X), np.array([0, 0, 0, 0]))


def test_early_stopping_triggers_before_max_iter() -> None:
    X = np.zeros((4, 1))
    y = np.array([0, 0, 1, 1])  # optimum is already at w=0, b=0

    model = LogisticRegression(
        learning_rate=0.1, max_iter=500, tol=1e-6, init="zeros"
    ).fit(X, y)

    assert model.n_iter_ == 2
    assert len(model.loss_history_) == 2


def test_refitting_resets_history_and_learned_state() -> None:
    X1 = np.array([[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]])
    y1 = np.array([0, 0, 1, 1])

    X2 = np.array([[-2.0], [2.0]])
    y2 = np.array([1, 0])  # flipped direction, different feature count

    model = LogisticRegression(learning_rate=0.2, max_iter=100, tol=0.0)
    model.fit(X1, y1)
    model.fit(X2, y2)

    assert model.n_features_in_ == 1
    assert model.coef_ is not None and model.coef_.shape == (1,)
    assert model.coef_[0] < 0.0
    assert len(model.loss_history_) == 100
    assert model.n_iter_ == 100


# ---------------------------------------------------------------------------
# 4. Determinism and reproducibility tests
# ---------------------------------------------------------------------------


def test_random_init_and_minibatch_are_deterministic_for_same_seed() -> None:
    rng = np.random.default_rng(0)
    X = np.vstack(
        [
            rng.normal(loc=-1.0, scale=1.0, size=(30, 3)),
            rng.normal(loc=1.0, scale=1.0, size=(30, 3)),
        ]
    )
    y = np.array([0] * 30 + [1] * 30)

    params = {
        "learning_rate": 0.05,
        "max_iter": 50,
        "l2_reg": 0.01,
        "tol": 0.0,
        "batch_size": 16,
        "init": "random",
    }

    m1 = LogisticRegression(**params, random_state=123).fit(X, y)
    m2 = LogisticRegression(**params, random_state=123).fit(X, y)
    m3 = LogisticRegression(**params, random_state=999).fit(X, y)

    assert m1.coef_ is not None and m2.coef_ is not None and m3.coef_ is not None
    assert np.array_equal(m1.coef_, m2.coef_)
    assert m1.intercept_ == m2.intercept_
    assert m1.loss_history_ == m2.loss_history_
    assert not np.array_equal(m1.coef_, m3.coef_)


def test_accepts_numpy_generator_for_random_state() -> None:
    X = np.array([[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    y = np.array([0, 0, 1, 1])

    m1 = LogisticRegression(
        max_iter=20, batch_size=2, init="random", random_state=np.random.default_rng(7)
    ).fit(X, y)
    m2 = LogisticRegression(
        max_iter=20, batch_size=2, init="random", random_state=np.random.default_rng(7)
    ).fit(X, y)

    assert m1.coef_ is not None and m2.coef_ is not None
    assert np.array_equal(m1.coef_, m2.coef_)
    assert m1.intercept_ == m2.intercept_


# ---------------------------------------------------------------------------
# 5. Invalid inputs and unfitted model tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"learning_rate": 0.0},
        {"learning_rate": -0.05},
        {"learning_rate": np.nan},
        {"learning_rate": np.inf},
        {"learning_rate": True},
        {"max_iter": 0},
        {"max_iter": -10},
        {"max_iter": 2.5},
        {"max_iter": True},
        {"l2_reg": -0.1},
        {"l2_reg": np.nan},
        {"l2_reg": np.inf},
        {"l2_reg": True},
        {"tol": -1e-6},
        {"tol": np.nan},
        {"tol": np.inf},
        {"batch_size": 0},
        {"batch_size": -4},
        {"batch_size": 2.5},
        {"batch_size": True},
        {"init": "xavier"},
        {"threshold": 0.0},
        {"threshold": 1.0},
        {"threshold": -0.1},
        {"threshold": 1.2},
        {"threshold": np.nan},
    ],
)
def test_init_rejects_invalid_hyperparameter_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        LogisticRegression(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fit_intercept": 1},
        {"fit_intercept": "true"},
        {"random_state": "42"},
        {"random_state": 3.14},
        {"random_state": True},
    ],
)
def test_init_rejects_invalid_hyperparameter_types(kwargs: dict[str, object]) -> None:
    with pytest.raises(TypeError):
        LogisticRegression(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("X", "y"),
    [
        (np.array([1.0, 2.0]), np.array([0, 1])),  # 1D X
        (np.ones((2, 2, 2)), np.array([0, 1])),  # 3D X
        (np.empty((0, 2)), np.empty((0,))),  # 0 samples
        (np.empty((2, 0)), np.array([0, 1])),  # 0 features
        (np.array([[1.0], [np.nan]]), np.array([0, 1])),  # NaN in X
        (np.array([[1.0], [np.inf]]), np.array([0, 1])),  # Inf in X
        (np.array([[1.0], [2.0]]), np.array([[0], [1]])),  # 2D y
        (np.array([[1.0], [2.0]]), np.array([0])),  # row mismatch
        (np.array([[1.0], [2.0]]), np.array([0.0, np.nan])),  # NaN in y
        (np.array([[1.0], [2.0]]), np.array([0, None], dtype=object)),  # None in y
        (np.array([[1.0], [2.0]]), np.array([1, 1])),  # only 1 class
        (np.array([[1.0], [2.0], [3.0]]), np.array([0, 1, 2])),  # 3 classes
    ],
)
def test_fit_rejects_invalid_inputs(X: np.ndarray, y: np.ndarray) -> None:
    model = LogisticRegression()
    with pytest.raises(ValueError):
        model.fit(X, y)
    assert model.is_fitted_ is False


def test_fit_rejects_non_numeric_features() -> None:
    model = LogisticRegression()
    with pytest.raises(TypeError):
        model.fit([["a", "b"], ["c", "d"]], [0, 1])


@pytest.mark.parametrize(
    "method_name",
    ["decision_function", "predict_proba", "predict"],
)
def test_inference_before_fit_raises_not_fitted_error(method_name: str) -> None:
    model = LogisticRegression()
    with pytest.raises(NotFittedError, match="not fitted"):
        getattr(model, method_name)(np.array([[1.0, 2.0]]))


def test_score_before_fit_raises_not_fitted_error() -> None:
    model = LogisticRegression()
    with pytest.raises(NotFittedError, match="not fitted"):
        model.score(np.array([[1.0, 2.0]]), np.array([0]))


@pytest.mark.parametrize(
    "X_bad",
    [
        np.array([1.0, 2.0]),  # 1D instead of 2D
        np.empty((0, 2)),  # 0 samples
        np.array([[1.0, 2.0, 3.0]]),  # wrong feature count
        np.array([[1.0, np.nan]]),  # NaN
        np.array([[1.0, np.inf]]),  # Inf
    ],
)
def test_inference_rejects_invalid_feature_inputs(X_bad: np.ndarray) -> None:
    X_train = np.array([[-1.0, -1.0], [1.0, 1.0]])
    y_train = np.array([0, 1])
    model = LogisticRegression(max_iter=10, learning_rate=0.1).fit(X_train, y_train)

    with pytest.raises(ValueError):
        model.decision_function(X_bad)
    with pytest.raises(ValueError):
        model.predict_proba(X_bad)
    with pytest.raises(ValueError):
        model.predict(X_bad)


def test_score_rejects_invalid_target_shape_or_length() -> None:
    X_train = np.array([[-1.0, -1.0], [1.0, 1.0]])
    y_train = np.array([0, 1])
    model = LogisticRegression(max_iter=10, learning_rate=0.1).fit(X_train, y_train)

    with pytest.raises(ValueError):
        model.score(X_train, np.array([[0], [1]]))  # 2D y
    with pytest.raises(ValueError):
        model.score(X_train, np.array([0]))  # length mismatch


# ---------------------------------------------------------------------------
# 6. Comparison with trusted library (scikit-learn)
# ---------------------------------------------------------------------------


def test_matches_scikit_learn_l2_logistic_regression() -> None:
    sk_linear_model = pytest.importorskip("sklearn.linear_model")

    rng = np.random.default_rng(7)
    n_per_class = 40
    X = np.vstack(
        [
            rng.normal(loc=[-0.8, -0.5], scale=1.0, size=(n_per_class, 2)),
            rng.normal(loc=[0.8, 0.5], scale=1.0, size=(n_per_class, 2)),
        ]
    )
    y = np.array([0] * n_per_class + [1] * n_per_class)
    n_samples = X.shape[0]
    l2_reg = 0.1

    # scikit-learn minimizes (1/2)||w||^2 + C * sum(loss_i);
    # dividing by (C * n) matches our (1/n) * sum(loss_i) + (l2_reg/2)||w||^2
    # when C = 1 / (n * l2_reg).
    ours = LogisticRegression(
        learning_rate=0.5,
        max_iter=5000,
        l2_reg=l2_reg,
        tol=1e-12,
    ).fit(X, y)

    # scikit-learn >= 1.10 minimizes:
    # (1/n) * sum(loss_i) + (alpha / (2 * n)) * ||w||^2
    # Matching our (l2_reg / 2) * ||w||^2 gives alpha = n_samples * l2_reg.
    sklearn_model = sk_linear_model.LogisticRegression(
        alpha=n_samples * l2_reg,
        solver="lbfgs",
        tol=1e-12,
        max_iter=1000,
    ).fit(X, y)

    assert ours.coef_ is not None and ours.intercept_ is not None
    assert np.allclose(ours.coef_, sklearn_model.coef_.ravel(), atol=1e-3)
    assert np.isclose(ours.intercept_, float(sklearn_model.intercept_[0]), atol=1e-3)
    assert np.allclose(ours.predict_proba(X), sklearn_model.predict_proba(X), atol=1e-3)
    assert np.array_equal(ours.predict(X), sklearn_model.predict(X))
