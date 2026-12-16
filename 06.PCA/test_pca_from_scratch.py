import unittest

import numpy as np
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from pca_from_scratch import myPCA


class ScratchPCATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        iris = load_iris()
        cls.X = StandardScaler().fit_transform(iris.data)

    def test_eigen_and_svd_match_sklearn_explained_variance(self):
        expected = PCA(n_components=2).fit(self.X)

        for method in ("eigen", "svd"):
            with self.subTest(method=method):
                actual = myPCA(n_components=2, method=method).fit(self.X)
                np.testing.assert_allclose(
                    actual.explained_variance_,
                    expected.explained_variance_,
                    rtol=1e-10,
                    atol=1e-12,
                )
                np.testing.assert_allclose(
                    actual.explained_variance_ratio_,
                    expected.explained_variance_ratio_,
                    rtol=1e-10,
                    atol=1e-12,
                )

    def test_eigen_and_svd_scores_match_sklearn_up_to_sign(self):
        expected = PCA(n_components=2).fit_transform(self.X)

        for method in ("eigen", "svd"):
            with self.subTest(method=method):
                actual = myPCA(n_components=2, method=method).fit_transform(self.X)
                np.testing.assert_allclose(
                    np.abs(actual),
                    np.abs(expected),
                    rtol=1e-9,
                    atol=1e-10,
                )

    def test_transform_uses_training_mean(self):
        model = myPCA(n_components=2, method="svd").fit(self.X)
        shifted_rows = self.X[:4] + 7.0

        expected = (shifted_rows - model.mean_) @ model.components_.T
        np.testing.assert_allclose(model.transform(shifted_rows), expected)

    def test_transform_accepts_one_new_observation(self):
        model = myPCA(n_components=2, method="svd").fit(self.X)

        transformed = model.transform(self.X[:1])

        self.assertEqual(transformed.shape, (1, 2))

    def test_both_methods_support_a_single_feature(self):
        one_feature = np.array([[1.0], [2.0], [4.0], [7.0]])

        for method in ("eigen", "svd"):
            with self.subTest(method=method):
                transformed = myPCA(1, method=method).fit_transform(one_feature)
                self.assertEqual(transformed.shape, (4, 1))

    def test_invalid_method_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "method"):
            myPCA(method="not-a-method")

    def test_invalid_component_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "n_components"):
            myPCA(n_components=5, method="eigen").fit(self.X)

    def test_transform_before_fit_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "fit"):
            myPCA().transform(self.X)


if __name__ == "__main__":
    unittest.main()
