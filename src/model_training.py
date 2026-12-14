"""
Model training for house-price regression.

Leakage discipline (hard requirement):
- Every model is trained inside a `sklearn.pipeline.Pipeline` whose feature
  branch is a `ColumnTransformer` (numeric: median impute + standard scale;
  categorical: one-hot with train-learned domains). The pipeline is `.fit()`
  -ed on the TRAIN split ONLY — imputers, encoders, and scalers therefore
  learn train-only statistics.
- Hyperparameter tuning (Ridge/Lasso `alpha`) runs via `cross_val_predict` /
  `GridSearchCV` on train folds only; the 80/20 test split is used exactly
  once, at the end, for final reporting.
- The selected pipeline + preprocessor + target-transform metadata are saved
  together so `src/predict.py` reproduces training-time preprocessing exactly.

Working target: log1p(saleprice) — justified by the right-skewed target
distribution (shown in the notebook). Report back-transformation is expm1.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import (LinearRegression, Lasso, Ridge,
                                  QuantileRegressor)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, KFold
from sklearn.pipeline import Pipeline

from config.settings import (MODEL_ALPHA_GRID, MODEL_BUNDLE_PATH, RANDOM_SEED,
                             TEST_SIZE)
from data_preprocessing import HousePreprocessor

MODEL_NAMES = ['linear_regression', 'ridge', 'lasso']


def make_preprocessor(absent_numeric: list = None,
                      absent_categorical: list = None,
                      drop_cats: list = None,
                      scale: bool = True) -> HousePreprocessor:
    """The exact preprocessor used during training (shared with serving)."""
    return HousePreprocessor(absent_numeric=absent_numeric,
                             absent_categorical=absent_categorical,
                             drop_cats=drop_cats, scale=scale)


def _estimator(name: str):
    if name == 'linear_regression':
        return LinearRegression()
    if name == 'ridge':
        return Ridge(alpha=1.0)
    if name == 'lasso':
        return Lasso(alpha=0.0, max_iter=20_000)
    raise ValueError(f'unknown model name: {name}')


def build_pipeline(model_name: str, preproc: HousePreprocessor,
                   alpha: float = None) -> Pipeline:
    """preproc -> estimator. `alpha` sets the regularisation strength for
    Ridge/Lasso (linear ignores it)."""
    if preproc is None:
        raise ValueError('build_pipeline requires a fitted-config preprocessor')
    est = _estimator(model_name)
    if alpha is not None and model_name in ('ridge', 'lasso'):
        est.set_params(alpha=alpha)
    return Pipeline([('features', preproc), ('model', est)])


def train_model(X_raw: pd.DataFrame, y: np.ndarray,
                model_name: str = 'ridge',
                preproc: HousePreprocessor = None,
                tune: bool = False,
                cv_folds: int = 5, n_jobs: int = 4) -> tuple:
    """
    Train one model on the TRAIN split. With `tune=True` a GridSearchCV over
    the documented alpha grid runs on train-only folds; otherwise the
    pipeline is fitted directly.

    Returns (model, preproc) — model is the refit Pipeline (with
    `.best_alpha_` / `.cv_nmse_` attached when tuned).
    """
    preproc = preproc if preproc is not None else make_preprocessor()
    pipe = build_pipeline(model_name, preproc)

    if not tune or model_name == 'linear_regression':
        pipe.fit(X_raw, y)
        # Return the FITTED preprocessor (the pipeline's embedded clone), not
        # the unfitted original — GridSearchCV/clone never touches the original.
        return pipe, pipe.named_steps['features']

    grid = {'model__alpha': MODEL_ALPHA_GRID[model_name]}
    cv = KFold(cv_folds, shuffle=True, random_state=RANDOM_SEED)
    search = GridSearchCV(pipe, grid, scoring='neg_mean_squared_error',
                          cv=cv, n_jobs=n_jobs)
    search.fit(X_raw, y)
    best = search.best_estimator_
    best.best_alpha_ = float(search.best_params_['model__alpha'])
    best.cv_nmse_ = float(-search.best_score_)
    best.search_space_ = grid
    # Same discipline as the untuned branch: return the FITTED preprocessor.
    return best, best.named_steps['features']


def cross_validate(pipe: Pipeline, X_raw: pd.DataFrame, y: np.ndarray,
                   folds: int = 5) -> dict:
    """
    K-fold CV on the TRAIN split only (never test): refits the *whole*
    pipeline (imputer + scaler + encoder + model) in each fold, so the
    reported RMSE/MAE/R2 are what a fresh model would actually get.
    """
    from sklearn.base import clone
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    kf = KFold(folds, shuffle=True, random_state=RANDOM_SEED)

    actuals = np.asarray(y)
    per_fold_rmse = []
    all_preds = np.empty_like(actuals, dtype=float)
    for tr, te in kf.split(actuals):
        p = clone(pipe)
        p.fit(X_raw.iloc[tr], actuals[tr])
        yt = p.predict(X_raw.iloc[te])
        all_preds[te] = yt
        per_fold_rmse.append(float(np.sqrt(mean_squared_error(actuals[te], yt))))

    return {
        'cv_rmse': float(np.sqrt(mean_squared_error(actuals, all_preds))),
        'cv_mae': float(mean_absolute_error(actuals, all_preds)),
        'cv_r2': float(r2_score(actuals, all_preds)),
        'cv_rmse_folds': per_fold_rmse,
    }


def save_bundle(model, preproc: HousePreprocessor,
                path: Path = None, meta: dict = None) -> Path:
    """Persist model + preprocessor + labels/meta in one joblib bundle."""
    path = path or MODEL_BUNDLE_PATH
    payload = {
        'pipeline': model,
        'preprocessor': preproc,
        'meta': meta or {},
    }
    joblib.dump(payload, path)
    return path


def load_bundle(path: Path = None) -> dict:
    path = path or MODEL_BUNDLE_PATH
    return joblib.load(path)


def write_comparison(rows: list, path: Path = None) -> pd.DataFrame:
    from config.settings import MODEL_COMPARISON_PATH
    path = path or MODEL_COMPARISON_PATH
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


# ---------------------------------------------------------------------------
# Prediction intervals (advanced) — quantile regression on the LOG target
# ---------------------------------------------------------------------------

def fit_prediction_intervals(X_raw: pd.DataFrame, y: np.ndarray,
                             preproc: HousePreprocessor,
                             alpha: float = 1e-3,
                             quantiles=(0.05, 0.25, 0.75, 0.95)):
    """
    QuantileRegressor (L1 pinball loss) per requested quantile, trained on
    the same train split. Returns {q: Pipeline}.
    Statistically appropriate here: no normal-error assumption, robust to the
    skewed residual structure of a hedonic price model.
    Note: alpha (elastic-net penalty) is not supported in all sklearn versions.
    """
    from sklearn.base import clone
    qregs = {}
    for q in quantiles:
        pipe = Pipeline([
            ('features', clone(preproc)),
            ('model', QuantileRegressor(quantile=q, solver='highs')),
        ])
        pipe.fit(X_raw, y)
        qregs[q] = pipe
    return qregs


def predict_intervals(X_raw: pd.DataFrame, qregs: dict) -> pd.DataFrame:
    """
    Per-row quantile predictions on the LOG scale (expm1 to invert).
    Independently-fitted quantile regressions can cross on individual rows
    (q75 > q95); the standard rearrangement fix (Chernozhukov, Fernández-Val
    & Galichon, 2010) sorts each row's quantile estimates, which provably
    improves accuracy under monotone loss.
    """
    raw = {q: np.asarray(pipe.predict(X_raw), dtype=float)
           for q, pipe in qregs.items()}
    qs = sorted(raw.keys())
    mat = np.column_stack([raw[q] for q in qs])
    mat = np.sort(mat, axis=1)          # per-row rearrangement
    return pd.DataFrame({q: mat[:, i] for i, q in enumerate(qs)})
