"""
Classifier registry: defaults, hyperparameter search spaces, and
construction utilities for the 7 algorithms compared in this study.

Two main entry points are exposed:

    get_default_estimators()       → for Task 3.2 baseline (no tuning)
    get_estimators_and_spaces()    → for Task 3.2 main / Task 4 (Optuna tuning)

Each algorithm has:
    - A class reference (so the rnCV class can instantiate fresh copies)
    - A function `<algo>_space(trial)` that returns a dict of suggested
      hyperparameters for one Optuna trial
    - A function `<algo>_fixed_params()` that returns parameters which
      are NOT tuned (random_state, solver, verbosity, etc.)

Hyperparameter ranges were chosen with the small-sample size (n=242) and
class imbalance in mind. Every range is wider than the default value so
Optuna has room to find better settings, while being narrow enough to
avoid wasting trials in clearly-overfit regions.

References for the choices are documented in the module docstrings of
each space function and in the report.
"""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from .preprocessing import get_catboost_cat_indices


# Master random seed. Individual estimator seeds are derived from this.
RANDOM_STATE = 42


# --- Logistic Regression (Elastic Net) ----------------------------------

def lr_fixed_params() -> dict:
    """
    Non-tuned parameters for LR with elastic-net regularization.

    saga is the only scikit-learn solver that supports elastic-net.
    max_iter is set high because saga is iterative and can be slow to
    converge on small standardized datasets. class_weight='balanced'
    handles the mild class imbalance (54/46 split).

    l1_ratio defaults to 0.5 (equal blend of L1/L2) so that baseline
    mode — where Optuna does NOT supply l1_ratio — has a valid
    LogisticRegression configuration. In tuning mode, lr_space()
    overrides this default with a value sampled from Optuna.
    """
    return {
        'penalty': 'elasticnet',
        'solver': 'saga',
        'max_iter': 5000,
        'class_weight': 'balanced',
        'random_state': RANDOM_STATE,
        'l1_ratio': 0.5,
    }


def lr_space(trial) -> dict:
    """
    LR Optuna space.

    C        : log-uniform [1e-3, 1e2] — 5 orders of magnitude. Small
               dataset → wide range so Optuna can find heavy regularization.
    l1_ratio : uniform [0, 1] — full range, lets Optuna trade off lasso
               (feature selection) vs ridge (smooth shrinkage).
    """
    return {
        **lr_fixed_params(),
        'C':        trial.suggest_float('C', 1e-3, 1e2, log=True),
        'l1_ratio': trial.suggest_float('l1_ratio', 0.0, 1.0),
    }


# --- Gaussian Naive Bayes -----------------------------------------------

def gnb_fixed_params() -> dict:
    """GNB has essentially no fixed parameters worth setting."""
    return {}


def gnb_space(trial) -> dict:
    """
    GNB has only one tunable parameter — the variance smoothing constant.
    Default is 1e-9. Range covers 6 orders of magnitude around it.
    """
    return {
        'var_smoothing': trial.suggest_float('var_smoothing', 1e-12, 1e-6, log=True),
    }


# --- Linear Discriminant Analysis ---------------------------------------

def lda_fixed_params() -> dict:
    """LDA has no parameters that should be fixed across all configurations."""
    return {}


def lda_space(trial) -> dict:
    """
    LDA Optuna space.

    solver    : {'svd', 'lsqr', 'eigen'}. svd is default. lsqr/eigen
                support shrinkage, which often helps on small datasets.
    shrinkage : conditional on solver. Only valid for lsqr/eigen, in [0,1].
                When 0 → no regularization; when 1 → diagonal covariance.

    Note: shrinkage is set to None when solver='svd' to avoid sklearn errors.
    """
    solver = trial.suggest_categorical('solver', ['svd', 'lsqr', 'eigen'])
    params = {'solver': solver}
    if solver in ('lsqr', 'eigen'):
        params['shrinkage'] = trial.suggest_float('shrinkage', 0.0, 1.0)
    return params


# --- Random Forest ------------------------------------------------------

def rf_fixed_params() -> dict:
    return {
        'n_jobs': -1,
        'random_state': RANDOM_STATE,
        'class_weight': 'balanced',
    }


def rf_space(trial) -> dict:
    """
    RF Optuna space.

    n_estimators     : [100, 500] — diminishing returns past ~500 for n=242.
    max_depth        : [3, 15] — primary regularizer. Shallow trees prevent
                       overfitting on small training folds (~193 samples).
    min_samples_leaf : [1, 20] — leaves with <5 samples are statistically
                       suspect on this dataset size.
    max_features     : {'sqrt', 'log2', 0.5} — default is 'sqrt'.
                       0.5 ≈ 6.5/13 features per split, slightly more inclusive.
    """
    return {
        **rf_fixed_params(),
        'n_estimators':     trial.suggest_int('n_estimators', 100, 500, step=50),
        'max_depth':        trial.suggest_int('max_depth', 3, 15),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 20),
        'max_features':     trial.suggest_categorical('max_features',
                                                      ['sqrt', 'log2', 0.5]),
    }


# --- LightGBM -----------------------------------------------------------

def lgbm_fixed_params() -> dict:
    return {
        'objective':    'binary',
        'metric':       'binary_logloss',
        'verbose':      -1,         # suppress LightGBM's flood of output
        'random_state': RANDOM_STATE,
        'n_jobs':       -1,
        'is_unbalance': True,       # LightGBM's class-imbalance handling
    }


def lgbm_space(trial) -> dict:
    """
    LightGBM Optuna space.

    n_estimators      : [100, 1000] — boosting tolerates more trees than RF
                        because each tree is weak.
    learning_rate     : log [1e-2, 0.3] — classic interaction with n_estimators.
    num_leaves        : [7, 127] — primary capacity knob (LightGBM uses
                        leaf-wise growth). Low end strongly regularizes.
    max_depth         : [-1, 15] — −1 = unlimited; redundant safety net.
    min_child_samples : [5, 30] — min samples per leaf.
    reg_alpha         : log [1e-8, 1.0] — L1 leaf regularization.
    reg_lambda        : log [1e-8, 1.0] — L2 leaf regularization.
    subsample         : [0.6, 1.0] — row sub-sampling per tree.
    colsample_bytree  : [0.6, 1.0] — feature sub-sampling per tree.
    """
    return {
        **lgbm_fixed_params(),
        'n_estimators':      trial.suggest_int('n_estimators', 100, 1000, step=50),
        'learning_rate':     trial.suggest_float('learning_rate', 1e-2, 0.3, log=True),
        'num_leaves':        trial.suggest_int('num_leaves', 7, 127),
        'max_depth':         trial.suggest_int('max_depth', -1, 15),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 30),
        'reg_alpha':         trial.suggest_float('reg_alpha', 1e-8, 1.0, log=True),
        'reg_lambda':        trial.suggest_float('reg_lambda', 1e-8, 1.0, log=True),
        'subsample':         trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree':  trial.suggest_float('colsample_bytree', 0.6, 1.0),
    }


# --- XGBoost ------------------------------------------------------------

def xgb_fixed_params() -> dict:
    return {
        'objective':    'binary:logistic',
        'eval_metric':  'logloss',
        'verbosity':    0,
        'random_state': RANDOM_STATE,
        'n_jobs':       -1,
        # 'use_label_encoder' is deprecated in xgboost ≥ 1.6 — leaving it
        # out keeps the warning quiet.
    }


def xgb_space(trial) -> dict:
    """
    XGBoost Optuna space (mirrors LightGBM where parameters overlap).

    Differs from LightGBM in:
      - depth-wise tree growth (so max_depth is the primary capacity knob)
      - gamma is XGBoost-specific — minimum loss reduction for a split,
        acts as a pruning regularizer.
    """
    return {
        **xgb_fixed_params(),
        'n_estimators':     trial.suggest_int('n_estimators', 100, 1000, step=50),
        'learning_rate':    trial.suggest_float('learning_rate', 1e-2, 0.3, log=True),
        'max_depth':        trial.suggest_int('max_depth', 3, 10),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'gamma':            trial.suggest_float('gamma', 0.0, 5.0),
        'reg_alpha':        trial.suggest_float('reg_alpha', 1e-8, 1.0, log=True),
        'reg_lambda':       trial.suggest_float('reg_lambda', 1e-8, 1.0, log=True),
        'subsample':        trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
    }


# --- CatBoost -----------------------------------------------------------

def catboost_fixed_params(available_cols=None) -> dict:
    """
    CatBoost fixed params.

    Parameters
    ----------
    available_cols : list of str, optional
        When feature selection has reduced the column set, pass the
        surviving column names here so we can recompute the cat_features
        indices to match the new layout. If None, uses the full 13-feature
        layout.

    Notes
    -----
    - cat_features tells CatBoost which columns (post-preprocessor) are
      categorical so it applies ordered target statistics natively.
    - allow_writing_files=False prevents CatBoost from creating
      catboost_info/ on disk during cross-validation.
    """
    return {
        'loss_function':       'Logloss',
        'eval_metric':         'AUC',
        'verbose':             False,
        'random_seed':         RANDOM_STATE,
        'cat_features':        get_catboost_cat_indices(available_cols),
        'allow_writing_files': False,
        'auto_class_weights':  'Balanced',
    }


def catboost_space(trial, available_cols=None) -> dict:
    """
    CatBoost Optuna space.

    Parameters
    ----------
    trial : optuna.Trial
    available_cols : list of str, optional
        Forwarded to catboost_fixed_params so cat_features stays
        consistent with the (possibly feature-selected) input layout.

    iterations      : [100, 1000] — number of boosting rounds.
    learning_rate   : log [1e-2, 0.3].
    depth           : [4, 10] — CatBoost uses symmetric trees, typically
                      shallower than XGBoost.
    l2_leaf_reg     : log [1, 10] — L2 leaf regularization. CatBoost's
                      primary regularization parameter.
    border_count    : [32, 255] — discretization granularity for
                      continuous features.
    random_strength : log [1e-9, 10] — noise added to splits, combats
                      overfitting on small datasets.
    """
    return {
        **catboost_fixed_params(available_cols),
        'iterations':      trial.suggest_int('iterations', 100, 1000, step=50),
        'learning_rate':   trial.suggest_float('learning_rate', 1e-2, 0.3, log=True),
        'depth':           trial.suggest_int('depth', 4, 10),
        'l2_leaf_reg':     trial.suggest_float('l2_leaf_reg', 1, 10, log=True),
        'border_count':    trial.suggest_int('border_count', 32, 255),
        'random_strength': trial.suggest_float('random_strength', 1e-9, 10, log=True),
    }


# --- Public API ---------------------------------------------------------

def get_estimators_and_spaces() -> tuple[dict[str, type], dict[str, callable]]:
    """
    Return parallel dicts of estimator classes and their Optuna spaces.

    Used by RepeatedNestedCV in tuning mode (Task 3.2 main, Task 4).

    Returns
    -------
    estimators : dict[str, type]
        e.g. {'LR': LogisticRegression, 'RF': RandomForestClassifier, ...}
    spaces : dict[str, callable]
        e.g. {'LR': lr_space, 'RF': rf_space, ...}
        Each space is a function (trial) -> dict[str, Any].
    """
    estimators = {
        'LR':       LogisticRegression,
        'GNB':      GaussianNB,
        'LDA':      LinearDiscriminantAnalysis,
        'RF':       RandomForestClassifier,
        'LGBM':     LGBMClassifier,
        'XGB':      XGBClassifier,
        'CatBoost': CatBoostClassifier,
    }
    spaces = {
        'LR':       lr_space,
        'GNB':      gnb_space,
        'LDA':      lda_space,
        'RF':       rf_space,
        'LGBM':     lgbm_space,
        'XGB':      xgb_space,
        'CatBoost': catboost_space,
    }
    return estimators, spaces


def get_default_estimators() -> dict[str, object]:
    """
    Return ready-to-use estimator instances with default hyperparameters
    (plus our fixed_params, which include random_state and minor
    quality-of-life settings like verbose=False).

    Used by RepeatedNestedCV in baseline mode (Task 3.2 baseline,
    no inner loop, no tuning).
    """
    return {
        'LR':       LogisticRegression(**lr_fixed_params()),
        'GNB':      GaussianNB(**gnb_fixed_params()),
        'LDA':      LinearDiscriminantAnalysis(**lda_fixed_params()),
        'RF':       RandomForestClassifier(**rf_fixed_params()),
        'LGBM':     LGBMClassifier(**lgbm_fixed_params()),
        'XGB':      XGBClassifier(**xgb_fixed_params()),
        'CatBoost': CatBoostClassifier(**catboost_fixed_params()),
    }