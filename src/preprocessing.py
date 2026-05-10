"""
Preprocessing builders for the Heart Disease classification pipeline.

Three preprocessor variants are exposed via the `build_preprocessor(name)`
dispatch function, one per estimator family:

    - 'linear'   : LR, GNB, LDA           (impute + scale + one-hot)
    - 'tree'     : RF, LightGBM, XGBoost  (impute + one-hot, no scaling)
    - 'catboost' : CatBoost               (impute only; categoricals raw int)

The mapping from estimator name to family lives in `_FAMILY_MAP`. Adding
a new estimator only requires editing that map, not the class itself.

All preprocessors are built fresh on each call so that the resulting
ColumnTransformer is unfitted — this is essential when the preprocessor
is fitted inside a cross-validation loop on training data only.
"""

import numpy as np
from typing import Optional
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# --- Column groupings (single source of truth) ---------------------------
# These reflect the Cleveland dataset's 13 features after the EDA.
# Edit here once if column conventions change.

CONTINUOUS_COLS  = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
BINARY_COLS      = ['sex', 'fbs', 'exang']
ORDINAL_COLS     = ['ca']
CATEGORICAL_COLS = ['cp', 'restecg', 'slope', 'thal']

ALL_FEATURE_COLS = CONTINUOUS_COLS + BINARY_COLS + ORDINAL_COLS + CATEGORICAL_COLS


# --- Estimator-family routing -------------------------------------------

_FAMILY_MAP = {
    'LR':       'linear',
    'GNB':      'linear',
    'LDA':      'linear',
    'RF':       'tree',
    'LGBM':     'tree',
    'XGB':      'tree',
    'CatBoost': 'catboost',
}


# --- Public API ----------------------------------------------------------

def build_preprocessor(estimator_name: str, available_cols: Optional[list] = None):
    """
    Return an unfitted preprocessor appropriate for `estimator_name`.

    Parameters
    ----------
    estimator_name : str
        Must be one of the keys in `_FAMILY_MAP`.
    available_cols : list of str, optional
        Subset of feature names actually present in the data. When
        feature selection has been applied upstream, only these columns
        will be passed to the preprocessor. Defaults to ALL_FEATURE_COLS.

    Returns
    -------
    BaseEstimator
        A fresh, unfitted sklearn-compatible transformer.
    """
    if estimator_name not in _FAMILY_MAP:
        raise ValueError(
            f'Unknown estimator: {estimator_name!r}. '
            f'Known: {list(_FAMILY_MAP)}'
        )

    if available_cols is None:
        available_cols = ALL_FEATURE_COLS

    # Build per-type column lists by intersecting with available_cols
    cont = [c for c in CONTINUOUS_COLS  if c in available_cols]
    bin_ = [c for c in BINARY_COLS      if c in available_cols]
    ord_ = [c for c in ORDINAL_COLS     if c in available_cols]
    cat  = [c for c in CATEGORICAL_COLS if c in available_cols]

    family = _FAMILY_MAP[estimator_name]
    if family == 'linear':
        return _build_linear_preprocessor(cont, bin_, ord_, cat)
    if family == 'tree':
        return _build_tree_preprocessor(cont, bin_, ord_, cat)
    if family == 'catboost':
        return _build_catboost_preprocessor(cont, bin_, ord_, cat)

    raise RuntimeError(f'No builder implemented for family {family!r}')


def get_catboost_cat_indices(available_cols: Optional[list] = None) -> list[int]:
    """
    Return column indices of categorical features in the CatBoost
    preprocessor's output. CatBoost needs these passed via cat_features=...
    so it can apply ordered target statistics natively.

    Parameters
    ----------
    available_cols : list of str, optional
        Subset of feature names actually present in the data (e.g. after
        mRMR feature selection). If None, assumes all 13 features are
        present.

    Returns
    -------
    list of int
        Indices of binary + categorical columns in the preprocessor's
        output. The output layout is always:
            [continuous(C), binary(B), ordinal(O), categorical(K)]
        where C, B, O, K are the counts of each type that survived
        feature selection.
    """
    if available_cols is None:
        cont = CONTINUOUS_COLS
        bin_ = BINARY_COLS
        ord_ = ORDINAL_COLS
        cat  = CATEGORICAL_COLS
    else:
        cont = [c for c in CONTINUOUS_COLS  if c in available_cols]
        bin_ = [c for c in BINARY_COLS      if c in available_cols]
        ord_ = [c for c in ORDINAL_COLS     if c in available_cols]
        cat  = [c for c in CATEGORICAL_COLS if c in available_cols]

    bin_start = len(cont)
    cat_start = len(cont) + len(bin_) + len(ord_)

    return (
        list(range(bin_start, bin_start + len(bin_))) +
        list(range(cat_start, cat_start + len(cat)))
    )


# --- Private builders ----------------------------------------------------

def _build_linear_preprocessor(cont, bin_, ord_, cat) -> ColumnTransformer:
    """For LR, GNB, LDA: impute + scale continuous/ordinal + one-hot encode."""
    transformers = []
    if cont:
        transformers.append(('cont', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler',  StandardScaler()),
        ]), cont))
    if bin_:
        transformers.append(('bin', SimpleImputer(strategy='most_frequent'), bin_))
    if ord_:
        transformers.append(('ord', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler',  StandardScaler()),
        ]), ord_))
    if cat:
        transformers.append(('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot',  OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ]), cat))
    return ColumnTransformer(transformers)


def _build_tree_preprocessor(cont, bin_, ord_, cat) -> ColumnTransformer:
    """For RF, LightGBM, XGBoost: impute + one-hot. No scaling (trees don't care)."""
    transformers = []
    if cont:
        transformers.append(('cont', SimpleImputer(strategy='median'), cont))
    if bin_:
        transformers.append(('bin', SimpleImputer(strategy='most_frequent'), bin_))
    if ord_:
        transformers.append(('ord', SimpleImputer(strategy='median'), ord_))
    if cat:
        transformers.append(('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot',  OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ]), cat))
    return ColumnTransformer(transformers)


def _build_catboost_preprocessor(cont, bin_, ord_, cat):
    """CatBoost preprocessor — adapts to the available subset of columns."""
    return _CatBoostPreprocessor(cont, bin_, ord_, cat)


class _CatBoostPreprocessor(BaseEstimator, TransformerMixin):
    """
    Single-step preprocessor for CatBoost: imputation + selective int cast.

    Parameters
    ----------
    cont, bin_, ord_, cat : list of str
        Column names in each category. Empty lists are allowed (e.g. when
        feature selection drops all features of one type).
    
    Stores per-column-group imputers fitted on training data only. On
    transform, applies imputation per column group, then casts the
    binary and categorical columns to int while leaving continuous
    and ordinal as float. The output is an object dtype numpy array.
    """
    def __init__(self, cont=None, bin_=None, ord_=None, cat=None):
        # sklearn convention: store params as-is, no preprocessing in __init__
        self.cont = cont
        self.bin_ = bin_
        self.ord_ = ord_
        self.cat = cat

    def fit(self, X, y=None):
        # Resolve effective column lists (default to ALL if not provided)
        self._cont_cols = self.cont if self.cont is not None else CONTINUOUS_COLS
        self._bin_cols  = self.bin_ if self.bin_ is not None else BINARY_COLS
        self._ord_cols  = self.ord_ if self.ord_ is not None else ORDINAL_COLS
        self._cat_cols  = self.cat  if self.cat  is not None else CATEGORICAL_COLS

        # Fit one imputer per non-empty column group
        self._cont_imputer = (
            SimpleImputer(strategy='median').fit(X[self._cont_cols])
            if self._cont_cols else None
        )
        self._bin_imputer = (
            SimpleImputer(strategy='most_frequent').fit(X[self._bin_cols])
            if self._bin_cols else None
        )
        self._ord_imputer = (
            SimpleImputer(strategy='median').fit(X[self._ord_cols])
            if self._ord_cols else None
        )
        self._cat_imputer = (
            SimpleImputer(strategy='most_frequent').fit(X[self._cat_cols])
            if self._cat_cols else None
        )

        self.n_features_in_ = (
            len(self._cont_cols) + len(self._bin_cols) +
            len(self._ord_cols) + len(self._cat_cols)
        )
        return self

    def transform(self, X):
        n_rows = X.shape[0]
        n_cols = self.n_features_in_
        out = np.empty((n_rows, n_cols), dtype=object)
        col = 0

        if self._cont_imputer is not None:
            data = self._cont_imputer.transform(X[self._cont_cols])
            for j in range(data.shape[1]):
                out[:, col] = data[:, j].astype(float); col += 1
        if self._bin_imputer is not None:
            data = self._bin_imputer.transform(X[self._bin_cols])
            for j in range(data.shape[1]):
                out[:, col] = data[:, j].astype(int); col += 1
        if self._ord_imputer is not None:
            data = self._ord_imputer.transform(X[self._ord_cols])
            for j in range(data.shape[1]):
                out[:, col] = data[:, j].astype(float); col += 1
        if self._cat_imputer is not None:
            data = self._cat_imputer.transform(X[self._cat_cols])
            for j in range(data.shape[1]):
                out[:, col] = data[:, j].astype(int); col += 1

        return out

    def get_cat_indices(self) -> list[int]:
        """Return indices of categorical columns in the output array."""
        n_cont = len(self._cont_cols)
        n_bin  = len(self._bin_cols)
        n_ord  = len(self._ord_cols)
        bin_start = n_cont
        cat_start = n_cont + n_bin + n_ord
        return (
            list(range(bin_start, bin_start + n_bin)) +
            list(range(cat_start, cat_start + len(self._cat_cols)))
        )