"""Principal Component Analysis implemented with the two SMLH book methods."""

from __future__ import annotations

import numpy as np


class myPCA:
    """Reduce data with covariance eigenvectors or singular values.

    The class keeps the API and two algorithm choices from the SMLH book.
    Samples are expected in rows and features in columns. Unlike the printed
    implementation, the class centers data itself and remembers the training
    mean so that transforming new observations is mathematically correct.
    """

    def __init__(self, n_components: int = 2, method: str = "svd") -> None:
        if method not in {"svd", "eigen"}:
            raise ValueError("method must be either 'svd' or 'eigen'")
        if not isinstance(n_components, (int, np.integer)) or n_components < 1:
            raise ValueError("n_components must be a positive integer")

        self.n_components = int(n_components)
        self.method = method
        self._is_fitted = False

    @staticmethod
    def _as_matrix(X: np.ndarray, *, min_samples: int = 1) -> np.ndarray:
        matrix = np.asarray(X, dtype=float)
        if matrix.ndim != 2:
            raise ValueError("X must be a two-dimensional matrix")
        if matrix.shape[0] < min_samples:
            raise ValueError(f"X must contain at least {min_samples} sample(s)")
        if not np.isfinite(matrix).all():
            raise ValueError("X must contain only finite values")
        return matrix

    def fit(self, X: np.ndarray) -> "myPCA":
        """Fit principal directions using the selected book algorithm."""

        matrix = self._as_matrix(X, min_samples=2)
        n_samples, n_features = matrix.shape
        max_components = min(n_samples, n_features)
        if self.n_components > max_components:
            raise ValueError(
                f"n_components must be between 1 and {max_components}"
            )

        self.mean_ = matrix.mean(axis=0)
        centered = matrix - self.mean_

        if self.method == "svd":
            _, singular_values, Vt = np.linalg.svd(
                centered, full_matrices=False
            )
            all_explained_variance = singular_values**2 / (n_samples - 1)
            all_components = Vt
            self.singular_values_ = singular_values[: self.n_components]
        else:
            covariance_matrix = centered.T @ centered / (n_samples - 1)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
            order = np.argsort(eigenvalues)[::-1]
            all_explained_variance = np.maximum(eigenvalues[order], 0.0)
            all_components = eigenvectors[:, order].T
            self.eigenvalues_ = all_explained_variance.copy()

        total_variance = all_explained_variance.sum()
        if total_variance <= 0:
            raise ValueError("PCA requires data with non-zero variance")

        self.components_ = all_components[: self.n_components]
        self.explained_variance_ = all_explained_variance[: self.n_components]
        self.explained_variance_ratio_ = self.explained_variance_ / total_variance
        self.cumulative_variance_ratio_ = np.cumsum(
            self.explained_variance_ratio_
        )
        self.n_features_in_ = n_features
        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project observations onto the fitted principal directions."""

        if not self._is_fitted:
            raise RuntimeError("fit must be called before transform")

        matrix = self._as_matrix(X)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X must contain {self.n_features_in_} features"
            )
        return (matrix - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit the model and return the reduced representation."""

        return self.fit(X).transform(X)


PCAFromScratch = myPCA
