import numpy as np
import pandas as pd

from sklearn.base import (
    BaseEstimator,
    TransformerMixin
)

from sklearn.utils.validation import check_is_fitted


class DuplicateFeatureRemover(
    BaseEstimator,
    TransformerMixin
):

    def fit(self, X, y=None):

        X_df = pd.DataFrame(X)

        self.n_features_in_ = X_df.shape[1]

        duplicate_mask = (
            X_df.T.duplicated().to_numpy()
        )

        self.keep_mask_ = ~duplicate_mask

        self.n_features_out_ = int(
            self.keep_mask_.sum()
        )

        return self

    def transform(self, X):

        check_is_fitted(self, "keep_mask_")

        X_array = np.asarray(X)

        if X_array.shape[1] != self.n_features_in_:
            raise ValueError(
                "Öznitelik sayısı uyuşmuyor."
            )

        return X_array[:, self.keep_mask_]


class CorrelationFeatureRemover(
    BaseEstimator,
    TransformerMixin
):

    def __init__(self, threshold=0.95):

        self.threshold = threshold

    def fit(self, X, y=None):

        X_df = pd.DataFrame(X)

        self.n_features_in_ = X_df.shape[1]

        correlation = (
            X_df.corr().abs().to_numpy()
        )

        kept_indices = []

        for current_idx in range(
            self.n_features_in_
        ):

            if not kept_indices:

                kept_indices.append(current_idx)
                continue

            correlations_with_kept = correlation[
                current_idx,
                kept_indices
            ]

            if not np.any(
                correlations_with_kept
                >= self.threshold
            ):

                kept_indices.append(current_idx)

        self.keep_indices_ = np.array(
            kept_indices,
            dtype=int
        )

        self.n_features_out_ = len(
            self.keep_indices_
        )

        return self

    def transform(self, X):

        check_is_fitted(self, "keep_indices_")

        X_array = np.asarray(X)

        if X_array.shape[1] != self.n_features_in_:
            raise ValueError(
                "Öznitelik sayısı uyuşmuyor."
            )

        return X_array[:, self.keep_indices_]