"""Tests for model_training: pipelines, CV, bundle save/load."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from config.settings import MODEL_ALPHA_GRID
from data_preprocessing import (feature_dictionaries,
                                drop_identifiers_and_sale)
from feature_engineering import make_engineered_features, log_target
from model_training import (build_pipeline, make_preprocessor, train_model,
                            cross_validate, save_bundle, load_bundle,
                            fit_prediction_intervals, predict_intervals)


@pytest.fixture(scope='module')
def engineered(synth):
    d = feature_dictionaries(synth)
    X = make_engineered_features(drop_identifiers_and_sale(synth))
    y = log_target(synth['saleprice']).to_numpy()
    return X, y, d


def test_all_three_models_fit_and_predict(engineered):
    X, y, d = engineered
    pre = make_preprocessor(absent_numeric=d['absent_num'],
                            absent_categorical=d['absent_cat'])
    for name in ['linear_regression', 'ridge', 'lasso']:
        m, pre_used = train_model(X, y, name, pre, tune=False)
        assert hasattr(m, 'predict')
        yp = m.predict(X.iloc[:5])
        assert yp.shape == (5,)


def test_tuning_attaches_best_alpha(engineered):
    X, y, d = engineered
    pre = make_preprocessor(absent_numeric=d['absent_num'],
                            absent_categorical=d['absent_cat'])
    for name in ['ridge', 'lasso']:
        m, _ = train_model(X, y, name, pre, tune=True, cv_folds=3)
        assert hasattr(m, 'best_alpha_')
        assert m.best_alpha_ in MODEL_ALPHA_GRID[name]
        assert hasattr(m, 'cv_nmse_')


def test_cv_refits_pipeline_per_fold(engineered):
    """CV RMSE must be WORSE than in-sample RMSE (imputer/scaler refit per
    fold; if someone evaluated on fitted stats, CV would look too good)."""
    X, y, d = engineered
    pre = make_preprocessor(absent_numeric=d['absent_num'],
                            absent_categorical=d['absent_cat'])
    m, _ = train_model(X, y, 'ridge', pre, tune=False)
    cv = cross_validate(m, X, y, folds=3)
    assert cv['cv_r2'] < 1.0
    assert cv['cv_rmse'] > 0
    assert len(cv['cv_rmse_folds']) == 3
    # in-sample (log-scale) RMSE must be strictly better than honest CV —
    # both computed on the SAME (log1p) scale, since cross_validate scores
    # the pipeline against the log-transformed target.
    from evaluation import regression_metrics
    in_sample = regression_metrics(y, m.predict(X), log_scale=True)['log_rmse']
    assert cv['cv_rmse'] > in_sample


def test_bundle_roundtrip(trained_bundle):
    b = load_bundle(trained_bundle['bundle_path'])
    assert 'pipeline' in b and 'preprocessor' in b and 'meta' in b
    assert b['meta']['model'] == 'ridge'


def test_prediction_intervals_fit_and_predict(engineered):
    """Prediction intervals from QuantileRegressor. Checks ordering & finiteness."""
    X, y, d = engineered
    pre = make_preprocessor(absent_numeric=d['absent_num'],
                            absent_categorical=d['absent_cat'])
    qregs = fit_prediction_intervals(X, y, pre)
    iv = predict_intervals(X.iloc[:20], qregs)
    # quantiles must be ordered (p05 <= median <= p95)
    import numpy as np
    p05, p75, p95 = iv[0.05].to_numpy(), iv[0.75].to_numpy(), iv[0.95].to_numpy()
    # Use a small epsilon for floating-point safety
    eps = 1e-4 * np.maximum(np.abs(p75), 1.0)
    assert (p05 <= p75 + eps).all(), "p05 exceeds p75"
    assert (p75 <= p95 + eps).all(), "p75 exceeds p95"
    # All values should be finite
    assert np.isfinite(p05).all() and np.isfinite(p75).all() and np.isfinite(p95).all()
