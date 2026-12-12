"""Unit and integration tests for Principal Component Analysis (PCA)."""

from __future__ import annotations

import unittest

import numpy as np

from my_package.decomposition.pca import PCA

try:
    from sklearn.datasets import load_wine
    from sklearn.decomposition import PCA as SklearnPCA

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class TestPCAValidation(unittest.TestCase):
    """Tests for initialization, invalid inputs, and unfitted model guards."""

    def test_init_defaults_and_numpy_integers(self) -> None:
        pca_default = PCA()
        self.assertEqual(pca_default.n_components, 2)
        self.assertIsNone(pca_default.components)
        self.assertIsNone(pca_default.mean)
        self.assertIsNone(pca_default.explained_variance)
        self.assertIsNone(pca_default.explained_variance_ratio)

        pca_custom = PCA(n_components=np.int64(3))
        self.assertEqual(pca_custom.n_components, 3)
        self.assertIsInstance(pca_custom.n_components, int)

    def test_invalid_n_components_raises_value_error(self) -> None:
        for bad_n in (0, -1, -5, 1.5, "2", None, True, False):
            with self.subTest(n_components=bad_n), self.assertRaises(ValueError):
                PCA(n_components=bad_n)

    def test_train_invalid_inputs_raise_value_error(self) -> None:
        pca = PCA(n_components=2)

        # 1D input
        with self.assertRaises(ValueError):
            pca.train(np.array([1.0, 2.0, 3.0]))

        # 3D input
        with self.assertRaises(ValueError):
            pca.train(np.zeros((4, 3, 2)))

        # Fewer than 2 samples
        with self.assertRaises(ValueError):
            pca.train(np.array([[1.0, 2.0, 3.0]]))

        with self.assertRaises(ValueError):
            pca.train(np.empty((0, 3)))

        # n_components exceeds n_features
        with self.assertRaises(ValueError):
            PCA(n_components=4).train(np.ones((5, 3)))

    def test_transform_before_train_raises_runtime_error(self) -> None:
        pca = PCA(n_components=2)
        with self.assertRaises(RuntimeError):
            pca.transform(np.array([[1.0, 2.0], [3.0, 4.0]]))

    def test_transform_invalid_inputs_raise_value_error(self) -> None:
        X = np.array([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [2.0, 4.0, 5.0]])
        pca = PCA(n_components=2).train(X)

        # 1D input
        with self.assertRaises(ValueError):
            pca.transform(np.array([1.0, 2.0, 3.0]))

        # 3D input
        with self.assertRaises(ValueError):
            pca.transform(np.zeros((2, 3, 1)))

        # Wrong number of features
        with self.assertRaises(ValueError):
            pca.transform(np.array([[1.0, 2.0]]))


class TestPCAAnalyticalExamples(unittest.TestCase):
    """Small hand-verifiable examples with exact closed-form eigenvalues and projections."""

    def test_axis_aligned_rectangle_exact_solution(self) -> None:
        # Shifted symmetric rectangle:
        # Centered coordinates are (-2, -1), (-2, 1), (2, -1), (2, 1).
        # Sample covariance (ddof=1) is diag(16/3, 4/3).
        offset = np.array([10.0, -5.0])
        X_centered = np.array(
            [
                [-2.0, -1.0],
                [-2.0, 1.0],
                [2.0, -1.0],
                [2.0, 1.0],
            ]
        )
        X = X_centered + offset

        pca = PCA(n_components=2)
        Z = pca.fit_transform(X)

        np.testing.assert_allclose(pca.mean, offset)
        np.testing.assert_allclose(pca.explained_variance, [16.0 / 3.0, 4.0 / 3.0])
        np.testing.assert_allclose(pca.explained_variance_ratio, [0.8, 0.2])

        # Principal axes must align with e1 and e2 up to sign
        np.testing.assert_allclose(np.abs(pca.components[:, 0]), [1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(np.abs(pca.components[:, 1]), [0.0, 1.0], atol=1e-12)

        # Projected magnitudes must match exact centered coordinates
        np.testing.assert_allclose(np.abs(Z), np.abs(X_centered), atol=1e-12)

    def test_collinear_diagonal_line_exact_solution(self) -> None:
        # Points lie strictly on y = x: mean = [2.5, 2.5].
        # Sample covariance is (5/3) * [[1, 1], [1, 1]] with eigenvalues [10/3, 0].
        X = np.array(
            [
                [1.0, 1.0],
                [2.0, 2.0],
                [3.0, 3.0],
                [4.0, 4.0],
            ]
        )

        pca_full = PCA(n_components=2).train(X)
        np.testing.assert_allclose(pca_full.mean, [2.5, 2.5])
        np.testing.assert_allclose(
            pca_full.explained_variance, [10.0 / 3.0, 0.0], atol=1e-12
        )
        np.testing.assert_allclose(
            pca_full.explained_variance_ratio, [1.0, 0.0], atol=1e-12
        )

        expected_axis = np.array([1.0, 1.0]) / np.sqrt(2.0)
        self.assertAlmostEqual(
            abs(float(np.dot(pca_full.components[:, 0], expected_axis))),
            1.0,
            places=12,
        )

        # Keeping only PC1 captures 100% of variance and exact signed distances along y = x
        pca_1d = PCA(n_components=1)
        Z_1d = pca_1d.fit_transform(X)
        expected_1d = np.array([-1.5, -0.5, 0.5, 1.5]) * np.sqrt(2.0)
        np.testing.assert_allclose(np.abs(Z_1d[:, 0]), np.abs(expected_1d), atol=1e-12)
        np.testing.assert_allclose(pca_1d.explained_variance_ratio, [1.0], atol=1e-12)

    def test_zero_variance_constant_matrix_handled_safely(self) -> None:
        X_const = np.full((6, 3), 7.5)
        pca = PCA(n_components=2)
        Z = pca.fit_transform(X_const)

        np.testing.assert_allclose(pca.mean, [7.5, 7.5, 7.5])
        np.testing.assert_allclose(pca.explained_variance, [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(pca.explained_variance_ratio, [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(Z, np.zeros((6, 2)), atol=1e-12)
        self.assertFalse(np.isnan(Z).any())


class TestPCACoreComputations(unittest.TestCase):
    """Unit tests verifying core mathematical invariants of PCA."""

    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        latent = rng.normal(size=(80, 3))
        mixing = np.array(
            [
                [3.0, 0.5, -0.2, 1.2, 0.4],
                [-1.0, 2.0, 0.8, -0.5, 1.5],
                [0.2, -0.4, 1.1, 0.9, -0.7],
            ]
        )
        noise = rng.normal(scale=0.15, size=(80, 5))
        self.X = latent @ mixing + noise + np.array([2.0, -3.0, 5.0, 0.5, -1.0])

    def test_mean_centering_and_zero_mean_projections(self) -> None:
        pca = PCA(n_components=3)
        Z = pca.fit_transform(self.X)

        np.testing.assert_allclose(pca.mean, np.mean(self.X, axis=0), atol=1e-12)
        np.testing.assert_allclose(np.mean(Z, axis=0), np.zeros(3), atol=1e-12)

    def test_orthonormal_components_and_uncorrelated_projections(self) -> None:
        pca = PCA(n_components=3)
        Z = pca.fit_transform(self.X)

        # Principal axes form an orthonormal set: W^T W = I
        np.testing.assert_allclose(
            pca.components.T @ pca.components,
            np.eye(3),
            atol=1e-12,
        )

        # Projected features are uncorrelated and have variances equal to explained_variance
        cov_Z = np.cov(Z, rowvar=False)
        np.testing.assert_allclose(cov_Z, np.diag(pca.explained_variance), atol=1e-10)

    def test_explained_variance_ordering_and_total_conservation(self) -> None:
        n_features = self.X.shape[1]
        pca = PCA(n_components=n_features).train(self.X)

        # Eigenvalues sorted in descending order and non-negative
        self.assertTrue(np.all(np.diff(pca.explained_variance) <= 1e-12))
        self.assertTrue(np.all(pca.explained_variance >= 0.0))

        # Total variance equals trace of sample covariance; ratios sum to 1
        cov_X = np.cov(self.X, rowvar=False)
        self.assertAlmostEqual(
            float(np.sum(pca.explained_variance)),
            float(np.trace(cov_X)),
            places=10,
        )
        self.assertAlmostEqual(
            float(np.sum(pca.explained_variance_ratio)),
            1.0,
            places=12,
        )

    def test_full_rank_reconstruction_recovers_original_data(self) -> None:
        n_features = self.X.shape[1]
        pca = PCA(n_components=n_features)
        Z = pca.fit_transform(self.X)
        X_reconstructed = Z @ pca.components.T + pca.mean

        np.testing.assert_allclose(X_reconstructed, self.X, atol=1e-10)

    def test_transform_uses_training_mean_for_new_data(self) -> None:
        X_train = self.X[:60]
        X_new = self.X[60:] + 10.0

        pca = PCA(n_components=2).train(X_train)
        Z_new = pca.transform(X_new)

        expected = (X_new - np.mean(X_train, axis=0)) @ pca.components
        np.testing.assert_allclose(Z_new, expected, atol=1e-12)
        # Shifted new data should not be re-centered to zero mean
        self.assertGreater(float(np.linalg.norm(np.mean(Z_new, axis=0))), 1.0)


class TestPCAContractAndDeterminism(unittest.TestCase):
    """Tests for output shapes, dtypes, API contracts, and deterministic execution."""

    def test_output_shapes_dtypes_and_method_chaining(self) -> None:
        rng = np.random.default_rng(7)
        for n_samples, n_features, n_components in [(10, 1, 1), (15, 4, 2), (20, 6, 6)]:
            with self.subTest(
                n_samples=n_samples,
                n_features=n_features,
                n_components=n_components,
            ):
                X = rng.normal(size=(n_samples, n_features))
                pca = PCA(n_components=n_components)
                trained = pca.train(X)

                self.assertIs(trained, pca)
                self.assertEqual(pca.components.shape, (n_features, n_components))
                self.assertEqual(pca.mean.shape, (n_features,))
                self.assertEqual(pca.explained_variance.shape, (n_components,))
                self.assertEqual(pca.explained_variance_ratio.shape, (n_components,))

                Z = pca.transform(X)
                self.assertEqual(Z.shape, (n_samples, n_components))
                self.assertTrue(np.issubdtype(Z.dtype, np.floating))

    def test_fit_alias_and_fit_transform_consistency(self) -> None:
        rng = np.random.default_rng(99)
        X = rng.normal(size=(30, 4))

        pca_train = PCA(n_components=2)
        self.assertIs(pca_train.train(X), pca_train)
        Z_train = pca_train.transform(X)

        pca_fit = PCA(n_components=2)
        self.assertIs(pca_fit.fit(X), pca_fit)
        Z_fit = pca_fit.transform(X)

        pca_ft = PCA(n_components=2)
        Z_ft = pca_ft.fit_transform(X)

        np.testing.assert_allclose(Z_train, Z_fit, atol=1e-12)
        np.testing.assert_allclose(Z_train, Z_ft, atol=1e-12)

    def test_accepts_python_list_inputs(self) -> None:
        X_list = [
            [1.0, 2.0, 3.0],
            [2.0, 3.0, 5.0],
            [3.0, 5.0, 7.0],
            [4.0, 6.0, 8.0],
        ]
        pca = PCA(n_components=2)
        Z = pca.fit_transform(X_list)
        Z_new = pca.transform([[2.5, 4.0, 6.0]])

        self.assertEqual(Z.shape, (4, 2))
        self.assertEqual(Z_new.shape, (1, 2))

    def test_deterministic_across_repeated_runs(self) -> None:
        rng = np.random.default_rng(2026)
        X = rng.normal(size=(50, 5))

        pca_1 = PCA(n_components=3)
        pca_2 = PCA(n_components=3)

        Z_1 = pca_1.fit_transform(X)
        Z_2 = pca_2.fit_transform(X)

        np.testing.assert_array_equal(pca_1.mean, pca_2.mean)
        np.testing.assert_array_equal(pca_1.components, pca_2.components)
        np.testing.assert_array_equal(
            pca_1.explained_variance, pca_2.explained_variance
        )
        np.testing.assert_array_equal(
            pca_1.explained_variance_ratio,
            pca_2.explained_variance_ratio,
        )
        np.testing.assert_array_equal(Z_1, Z_2)


@unittest.skipUnless(HAS_SKLEARN, "scikit-learn is not installed")
class TestPCASklearnComparison(unittest.TestCase):
    """Parity tests comparing PCA against scikit-learn's PCA implementation."""

    def _assert_matches_sklearn(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        n_components: int,
    ) -> None:
        ours = PCA(n_components=n_components).train(X_train)
        sk = SklearnPCA(n_components=n_components).fit(X_train)

        np.testing.assert_allclose(ours.mean, sk.mean_, atol=1e-10)
        np.testing.assert_allclose(
            ours.explained_variance,
            sk.explained_variance_,
            rtol=1e-7,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            ours.explained_variance_ratio,
            sk.explained_variance_ratio_,
            rtol=1e-7,
            atol=1e-10,
        )

        # Eigenvectors are unique up to a +/-1 sign flip when eigenvalues are distinct
        # Note: our components has shape (n_features, n_components);
        # sklearn.components_ has shape (n_components, n_features).
        signs = np.sign(np.sum(ours.components * sk.components_.T, axis=0))
        signs[signs == 0.0] = 1.0

        np.testing.assert_allclose(
            ours.components * signs,
            sk.components_.T,
            rtol=1e-7,
            atol=1e-10,
        )

        Z_train_ours = ours.transform(X_train) * signs
        Z_train_sk = sk.transform(X_train)
        np.testing.assert_allclose(Z_train_ours, Z_train_sk, rtol=1e-7, atol=1e-10)

        Z_test_ours = ours.transform(X_test) * signs
        Z_test_sk = sk.transform(X_test)
        np.testing.assert_allclose(Z_test_ours, Z_test_sk, rtol=1e-7, atol=1e-10)

    def test_matches_sklearn_on_synthetic_correlated_data(self) -> None:
        rng = np.random.default_rng(123)
        A = rng.normal(size=(6, 6))
        X = rng.normal(size=(120, 6)) @ A + np.arange(6, dtype=float)
        self._assert_matches_sklearn(X[:90], X[90:], n_components=3)

    def test_matches_sklearn_on_standardized_wine_dataset(self) -> None:
        wine = load_wine()
        X_raw = wine.data.astype(float)
        X_scaled = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)
        self._assert_matches_sklearn(X_scaled[:140], X_scaled[140:], n_components=4)


if __name__ == "__main__":
    unittest.main()
