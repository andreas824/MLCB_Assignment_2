"""
Model-agnostic feature selection wrapper for the rnCV pipeline.

This module exposes one class: MRMRSelector — an sklearn-compatible
transformer that wraps the mRMR (minimum Redundancy Maximum Relevance)
algorithm from the `mrmr_selection` package.

Why a wrapper?
--------------
The mrmr_selection package exposes a standalone function `mrmr_classif`,
not a class. Wrapping it in an sklearn-style class gives us:

  - .fit(X, y) / .transform(X) so it slots into sklearn.Pipeline cleanly.
  - .get_support() to expose the selected feature names — required by
    the rnCV class for stability tracking across folds.
  - Proper fit/transform separation: selection happens in .fit() on
    training data only, and .transform() applies the cached selection
    to the test data without re-running mRMR — this is essential for
    leakage-free cross-validation.

Why not a generic FeatureSelector that wraps any scoring function?
------------------------------------------------------------------
Keeping the class purpose-specific (mRMR only) keeps it small (~50 lines)
and makes the rnCV class's interaction with it predictable. If we later
want to compare with a different selector (e.g., Boruta), we add a
sibling class — sklearn's duck-typed transformer protocol handles
polymorphism for us.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from mrmr import mrmr_classif


class MRMRSelector(BaseEstimator, TransformerMixin):
    """
    sklearn-compatible wrapper around mrmr_classif.

    Parameters
    ----------
    k : int
        Number of features to select.
    relevance : {'f', 'rf', 'mi'}, default 'f'
        Statistic for feature-target relevance:
            'f'  : F-statistic (default in mrmr_selection; fast).
            'rf' : Random Forest feature importance (slower).
            'mi' : Mutual information (most theoretically faithful to
                   original mRMR but noisier on small datasets).
    redundancy : {'c'}, default 'c'
        Redundancy measure: 'c' = Pearson correlation between features.
    n_jobs : int, default -1
        Parallelism for relevance computation.

    Attributes (after fit)
    ----------------------
    selected_features_ : list[str]
        Column names selected by mRMR, in mRMR ranking order.
    feature_names_in_ : list[str]
        Original column names seen during fit.
    """

    def __init__(self, k: int = 7, relevance: str = 'f',
                 redundancy: str = 'c', n_jobs: int = -1):
        self.k = k
        self.relevance = relevance
        self.redundancy = redundancy
        self.n_jobs = n_jobs

    def fit(self, X, y):
        """
        Run mRMR on (X, y) and cache the selected feature names.

        X is expected to be a pandas DataFrame so feature names are
        preserved through the selection. If a numpy array is passed,
        we wrap it with positional column names ('f0', 'f1', ...).
        """
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=[f'f{i}' for i in range(X.shape[1])])

        self.feature_names_in_ = list(X.columns)

        # Cap k at the number of available features to avoid mrmr errors
        k_eff = min(self.k, X.shape[1])

        # mrmr_selection requires X.index == y.index. When called inside
        # cross_val_score, X is a sliced DataFrame (e.g., index [3, 7, 12, ...])
        # while y is a numpy array. We reset both to a fresh RangeIndex so
        # they align.
        X_aligned = X.reset_index(drop=True)
        y_aligned = pd.Series(y).reset_index(drop=True)

        self.selected_features_ = mrmr_classif(
            X=X_aligned, y=y_aligned,
            K=k_eff,
            relevance=self.relevance,
            redundancy=self.redundancy,
            n_jobs=self.n_jobs,
            show_progress=False,
        )
        return self

    def transform(self, X):
        """
        Subset X to the columns selected during .fit().

        Returns a DataFrame (preserving column names) when X is a DataFrame,
        otherwise returns a numpy array. This preserves named-column flow
        through any downstream sklearn-style preprocessor.

        Note
        ----
        The RepeatedNestedCV class does NOT call this transform() directly.
        It uses manual DataFrame subsetting (X[selected_features]) to keep
        explicit control over the feature subset that flows into the
        algorithm-specific preprocessor (which needs to know which columns
        are present to build the right ColumnTransformer). This method is
        retained for compatibility with sklearn Pipeline use cases.
        """
        if isinstance(X, pd.DataFrame):
            return X[self.selected_features_]
        # numpy fallback: map names back to positions
        col_to_idx = {name: i for i, name in enumerate(self.feature_names_in_)}
        idx = [col_to_idx[f] for f in self.selected_features_]
        return X[:, idx]

    def get_support(self) -> list[str]:
        """Return the names of selected features (in mRMR rank order)."""
        return list(self.selected_features_)