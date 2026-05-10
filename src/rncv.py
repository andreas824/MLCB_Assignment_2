"""
Repeated Nested Cross-Validation (rnCV) for classifier benchmarking.

This module exposes a single class, RepeatedNestedCV, that orchestrates
the full nested cross-validation procedure described in the assignment:

    R repetitions (default 10) of N-fold outer CV (default 5),
    each outer training fold tuned via K-fold inner CV (default 3)
    using Optuna with TPE sampling (default 50 trials per fold).

The class supports three modes via constructor flags:

    1. Baseline (tune_hyperparams=False):
       Default hyperparameters, no inner loop. Used for Task 3.2 baseline.

    2. Tuned rnCV (tune_hyperparams=True):
       Full nested CV with Optuna tuning. Used for Task 3.2 main run.

    3. Tuned rnCV + feature selection (feature_selector=...):
       Adds model-agnostic feature selection in the outer loop. Used for
       Task 4.

Output is a dict mapping each algorithm name to a pandas DataFrame of
shape (R*N, n_metrics), indexed by (round, fold). Plus a summarize()
method that computes median + bootstrap 95% CI per metric per algorithm.
"""

from __future__ import annotations

import time
import warnings
from copy import deepcopy
from typing import Optional, Union

import numpy as np
import pandas as pd
import optuna
from sklearn.base import BaseEstimator
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from .preprocessing import build_preprocessor
from .metrics import (
    compute_all_metrics, bootstrap_median_ci,
    METRIC_NAMES, INNER_SCORER,
)


# Suppress Optuna's per-trial logging — we have our own progress reporting
optuna.logging.set_verbosity(optuna.logging.WARNING)


class RepeatedNestedCV:
    """
    Repeated Nested Cross-Validation orchestrator.

    Parameters
    ----------
    estimators : dict[str, type | BaseEstimator]
        Dict mapping algorithm name to either a classifier class (when
        tune_hyperparams=True) or an instantiated estimator (when False).
        Example tuning mode:    {'LR': LogisticRegression, 'RF': RandomForestClassifier}
        Example baseline mode:  {'LR': LogisticRegression(C=1.0), ...}

    param_spaces : dict[str, callable], optional
        Dict mapping algorithm name to a function (trial) -> dict of
        hyperparameters. Required when tune_hyperparams=True. Each
        function uses Optuna's trial.suggest_* APIs.

    feature_selector : object, optional
        Object exposing fit(X, y), transform(X), and get_support() ->
        list[str]. When provided, it is fitted on each outer training
        fold and applied before classifier training. Use MRMRSelector
        from feature_selection.py.

    n_rounds : int, default 10
        Number of repetitions (R).
    n_outer : int, default 5
        Outer-loop folds (N).
    n_inner : int, default 3
        Inner-loop folds (K). Ignored when tune_hyperparams=False.
    tune_hyperparams : bool, default True
        If False, runs the outer loop only with default hyperparameters
        (Task 3.2 baseline mode).
    n_trials : int, default 50
        Optuna trials per inner-loop study. Ignored when tune_hyperparams=False.

    inner_metric : str, default 'matthews_corrcoef'
        sklearn scorer string for inner-loop optimization.
    outer_metrics : list[str], optional
        Subset of metric names to compute in the outer loop. Defaults
        to all metrics in METRIC_NAMES.

    random_state : int, default 42
        Master seed. Per-round seeds are derived as random_state + r.
    n_jobs : int, default -1
        Parallelism for inner-loop CV (passed to cross_val_score).
    verbose : bool, default True
        If True, print progress per algorithm and per round.

    Attributes (after fit_evaluate)
    -------------------------------
    results_ : dict[str, pd.DataFrame]
        Per-algorithm metrics. Index = MultiIndex(round, fold).
    selection_log_ : dict[str, list[tuple[int, int, list[str]]]]
        Per-algorithm log of (round, fold, selected_features). Only
        populated when feature_selector is set.
    best_params_log_ : dict[str, list[dict]]
        Per-algorithm log of best hyperparameters per outer fold.
    """

    def __init__(
        self,
        estimators: dict,
        param_spaces: Optional[dict] = None,
        feature_selector=None,
        n_rounds: int = 10,
        n_outer: int = 5,
        n_inner: int = 3,
        tune_hyperparams: bool = True,
        n_trials: int = 50,
        inner_metric: str = INNER_SCORER,
        outer_metrics: Optional[list[str]] = None,
        random_state: int = 42,
        n_jobs: int = -1,
        verbose: bool = True,
    ):
        # Validation
        if tune_hyperparams and param_spaces is None:
            raise ValueError(
                'param_spaces must be provided when tune_hyperparams=True'
            )
        if tune_hyperparams:
            missing = set(estimators) - set(param_spaces or {})
            if missing:
                raise ValueError(
                    f'param_spaces missing entries for: {sorted(missing)}'
                )

        if outer_metrics is not None:
            unknown = set(outer_metrics) - set(METRIC_NAMES)
            if unknown:
                raise ValueError(
                    f'Unknown outer_metrics: {sorted(unknown)}. '
                    f'Available: {METRIC_NAMES}'
                )

        self.estimators = estimators
        self.param_spaces = param_spaces or {}
        self.feature_selector = feature_selector
        self.n_rounds = n_rounds
        self.n_outer = n_outer
        self.n_inner = n_inner
        self.tune_hyperparams = tune_hyperparams
        self.n_trials = n_trials
        self.inner_metric = inner_metric
        self.outer_metrics = outer_metrics or list(METRIC_NAMES)
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose

        # Populated after fit_evaluate
        self.results_: dict[str, pd.DataFrame] = {}
        self.selection_log_: dict[str, list] = {}
        self.best_params_log_: dict[str, list] = {}

    # =====================================================================
    # Main entry point
    # =====================================================================

    def fit_evaluate(self, X, y) -> dict[str, pd.DataFrame]:
        """
        Run the full rnCV procedure for every estimator.

        Parameters
        ----------
        X : pandas DataFrame, shape (n_samples, n_features)
        y : array-like, shape (n_samples,)

        Returns
        -------
        results : dict[str, pd.DataFrame]
            Per-algorithm metric DataFrames, also stored in self.results_.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError('X must be a pandas DataFrame for rnCV.')
        y = np.asarray(y)

        for algo_name in self.estimators:
            if self.verbose:
                mode = 'tuned' if self.tune_hyperparams else 'default'
                fs = ' + FS' if self.feature_selector is not None else ''
                print(f'\n[{algo_name}] starting rnCV ({mode}{fs})')

            algo_results, selections, best_params = self._run_single_algorithm(
                algo_name, X, y
            )

            self.results_[algo_name] = algo_results
            self.selection_log_[algo_name] = selections
            self.best_params_log_[algo_name] = best_params

            if self.verbose:
                med = algo_results['MCC'].median()
                print(f'[{algo_name}] done — median MCC = {med:.4f}')

        return self.results_

    # =====================================================================
    # Per-algorithm orchestrator
    # =====================================================================

    def _run_single_algorithm(self, algo_name: str, X: pd.DataFrame, y: np.ndarray):
        """
        Execute R rounds × N outer folds for one algorithm.

        Returns
        -------
        results_df : pd.DataFrame
            Index = MultiIndex(round, fold). Columns = self.outer_metrics.
        selections : list[tuple[int, int, list[str]]]
            (round, fold, selected_feature_names) per outer fold.
            Empty if feature_selector is None.
        best_params : list[dict]
            Best Optuna params per outer fold. Empty in baseline mode.
        """
        rows = []
        selections = []
        best_params = []

        t0 = time.time()
        for r in range(self.n_rounds):
            seed = self.random_state + r
            outer = StratifiedKFold(
                n_splits=self.n_outer, shuffle=True, random_state=seed
            )

            for fold_i, (train_idx, test_idx) in enumerate(outer.split(X, y)):
                X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
                y_tr, y_te = y[train_idx], y[test_idx]

                fold_metrics, fold_selected, fold_params = self._run_outer_fold(
                    algo_name, X_tr, y_tr, X_te, y_te, seed
                )

                rows.append({'round': r, 'fold': fold_i, **fold_metrics})

                if fold_selected is not None:
                    selections.append((r, fold_i, fold_selected))
                if fold_params is not None:
                    best_params.append({'round': r, 'fold': fold_i, **fold_params})

            if self.verbose:
                elapsed = time.time() - t0
                print(f'  round {r+1}/{self.n_rounds} done '
                      f'(elapsed: {elapsed:.0f}s)')

        results_df = (
            pd.DataFrame(rows)
              .set_index(['round', 'fold'])
              [self.outer_metrics]
        )
        return results_df, selections, best_params

    # =====================================================================
    # Single outer-fold logic
    # =====================================================================

    def _run_outer_fold(self, algo_name, X_tr, y_tr, X_te, y_te, seed):
        """
        Process one outer fold:
          1. Optionally fit feature selector on training fold.
          2. If tuning, run Optuna inner loop on training fold.
          3. Build fresh pipeline with selected features and best params.
          4. Fit on full outer-train.
          5. Evaluate on outer-test.
        """
        # --- Step 1: Feature selection (outer-train only) --------------
        selected_features = None
        if self.feature_selector is not None:
            fs = deepcopy(self.feature_selector)
            fs.fit(X_tr, y_tr)
            selected_features = list(fs.get_support())
            X_tr_fs = X_tr[selected_features]
            X_te_fs = X_te[selected_features]
        else:
            X_tr_fs, X_te_fs = X_tr, X_te

        # --- Step 2: Hyperparameter tuning (inner loop) ----------------
        if self.tune_hyperparams:
            best_params = self._run_inner_loop(
                algo_name, X_tr_fs, y_tr, seed, available_cols=selected_features
            )
        else:
            best_params = None  # use estimator's existing params

        # --- Step 3: Build final pipeline for this fold ----------------
        pipeline = self._build_pipeline(
            algo_name, best_params, available_cols=selected_features
        )

        # --- Step 4: Fit on outer-train --------------------------------
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pipeline.fit(X_tr_fs, y_tr)

        # --- Step 5: Evaluate on outer-test ----------------------------
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            metrics = compute_all_metrics(pipeline, X_te_fs, y_te)

        # Subset metrics to those requested in outer_metrics
        metrics = {k: metrics[k] for k in self.outer_metrics}

        return metrics, selected_features, best_params

    # =====================================================================
    # Inner Optuna loop
    # =====================================================================

    def _cv_score_deepcopy(self, pipe, X, y, splitter):
        """
        Manual k-fold CV using deepcopy instead of sklearn.clone.

        sklearn's cross_val_score internally calls clone() on the
        estimator, which fails for CatBoostClassifier (its __init__
        mutates cat_features). We bypass this by using deepcopy.

        Returns
        -------
        list of float
            Per-fold scores for self.inner_metric.
        """
        from sklearn.metrics import get_scorer
        scorer = get_scorer(self.inner_metric)
        scores = []
        for train_idx, val_idx in splitter.split(X, y):
            X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_va = y[train_idx], y[val_idx]
            pipe_copy = deepcopy(pipe)
            try:
                pipe_copy.fit(X_tr, y_tr)
                scores.append(float(scorer(pipe_copy, X_va, y_va)))
            except Exception:
                scores.append(float('nan'))
        return scores

    def _run_inner_loop(self, algo_name, X_tr, y_tr, seed, available_cols=None):
        """
        Run an Optuna study on the outer-train fold. Returns the full
        params dict (fixed + tuned) used by the best trial.

        We use a callback to capture the complete params dict (including
        non-tuned fixed params merged inside the space function), since
        Optuna's study.best_params only includes parameters passed to
        trial.suggest_*.
        """
        cls = self.estimators[algo_name]
        space_fn = self.param_spaces[algo_name]
        inner_splitter = StratifiedKFold(
            n_splits=self.n_inner, shuffle=True, random_state=seed
        )

        # Capture full params per trial (fixed + tuned) keyed by trial number
        params_by_trial = {}

        # Some space functions accept an extra `available_cols` parameter
        # so they can build estimator settings that depend on the active
        # column subset (currently only CatBoost, whose cat_features must
        # match the post-feature-selection layout).
        import inspect
        space_accepts_cols = (
            'available_cols' in inspect.signature(space_fn).parameters
        )

        def objective(trial):
            if space_accepts_cols:
                params = space_fn(trial, available_cols=available_cols)
            else:
                params = space_fn(trial)
            params_by_trial[trial.number] = params
            pipe = self._build_pipeline_from_params(
                algo_name, cls, params, available_cols
            )
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                scores = self._cv_score_deepcopy(pipe, X_tr, y_tr, inner_splitter)
            mean_score = float(np.nanmean(scores))
            # If all folds failed, return a very low score so Optuna avoids
            # this region without crashing.
            if np.isnan(mean_score):
                return -1e9
            return mean_score

        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(direction='maximize', sampler=sampler)
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        return params_by_trial[study.best_trial.number]

    # =====================================================================
    # Pipeline construction
    # =====================================================================

    def _build_pipeline(self, algo_name, best_params, available_cols=None):
        """
        Build a fitted-ready Pipeline for the outer-fold refit step.

        - In tuning mode: uses the algorithm class + best_params from Optuna,
          merged with the estimator's fixed params from estimators.py.
        - In baseline mode: uses the pre-instantiated estimator as-is.
        """
        if self.tune_hyperparams:
            cls = self.estimators[algo_name]
            return self._build_pipeline_from_params(
                algo_name, cls, best_params, available_cols
            )
        else:
            est = deepcopy(self.estimators[algo_name])
            return Pipeline([
                ('preprocessor', build_preprocessor(algo_name, available_cols)),
                ('classifier',   est),
            ])

    def _build_pipeline_from_params(self, algo_name, cls, params, available_cols=None):
        """
        Construct a Pipeline given algorithm class and a dict of params.
        Used both inside Optuna trials and for the final outer-fold refit.
        """
        return Pipeline([
            ('preprocessor', build_preprocessor(algo_name, available_cols)),
            ('classifier',   cls(**params)),
        ])

    # =====================================================================
    # Result summarization
    # =====================================================================

    def summarize(self, confidence_level: float = 0.95) -> pd.DataFrame:
        """
        Return median + bootstrap CI for each metric, per algorithm.

        Returns
        -------
        pd.DataFrame
            MultiIndex columns (metric, statistic) where statistic ∈
            {'median', 'ci_low', 'ci_high'}.
        """
        if not self.results_:
            raise RuntimeError('Call fit_evaluate before summarize.')

        rows = []
        for algo_name, df in self.results_.items():
            row = {'algorithm': algo_name}
            for metric in self.outer_metrics:
                vals = df[metric].values
                low, high = bootstrap_median_ci(
                    vals, confidence_level=confidence_level
                )
                row[(metric, 'median')] = float(np.nanmedian(vals))
                row[(metric, 'ci_low')] = low
                row[(metric, 'ci_high')] = high
            rows.append(row)

        out = pd.DataFrame(rows).set_index('algorithm')
        # Ensure MultiIndex on columns
        out.columns = pd.MultiIndex.from_tuples(
            [c if isinstance(c, tuple) else (c, '') for c in out.columns]
        )
        return out

    # =====================================================================
    # Feature-selection stability
    # =====================================================================

    def get_selection_frequency(
        self,
        algo_name: Optional[str] = None,
        threshold: float = 0.8,
    ) -> pd.DataFrame:
        """
        Return per-feature selection frequency across all (round, fold)
        outer iterations.

        Parameters
        ----------
        algo_name : str, optional
            If provided, return frequencies only for this algorithm.
            Otherwise, returns frequencies for the first algorithm
            (typically used when only the winner is being analyzed).
        threshold : float, default 0.8
            Frequency threshold for the 'selected' boolean column.

        Returns
        -------
        pd.DataFrame
            Sorted descending by frequency. Columns: count, frequency, selected.
        """
        if not self.selection_log_:
            raise RuntimeError(
                'No feature selection log. Was feature_selector provided?'
            )

        if algo_name is None:
            algo_name = next(iter(self.selection_log_))

        log = self.selection_log_[algo_name]
        if not log:
            raise RuntimeError(
                f'No selections recorded for {algo_name!r}. '
                'Was feature_selector set when fit_evaluate was called?'
            )

        n_total = len(log)
        from collections import Counter
        counter = Counter()
        for _, _, feats in log:
            counter.update(feats)

        df = pd.DataFrame([
            {'feature': feat,
             'count': count,
             'frequency': count / n_total,
             f'selected (>={threshold:.0%})': (count / n_total) >= threshold}
            for feat, count in counter.most_common()
        ]).set_index('feature')

        return df

    def get_best_hyperparams(self, algo_name: str) -> pd.DataFrame:
        """Return per-fold best Optuna hyperparameters for one algorithm."""
        if algo_name not in self.best_params_log_:
            raise KeyError(f'No record for algorithm {algo_name!r}')
        log = self.best_params_log_[algo_name]
        if not log:
            return pd.DataFrame()  # baseline mode — nothing to return
        return pd.DataFrame(log).set_index(['round', 'fold'])