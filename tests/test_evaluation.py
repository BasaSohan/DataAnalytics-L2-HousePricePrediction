"""Tests for evaluation: hand-computed metrics, plots, coefficient table."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from evaluation import (regression_metrics, coefficient_table,
                        multicollinearity_check, plot_actual_vs_predicted,
                        plot_residuals, plot_target_distribution,
                        plot_coefficients, plot_multicollinearity)


def test_regression_metrics_hand_computed():
    """Perfect predictions → R²=1, MAE=RMSE=MSE=0."""
    y = np.array([100_000., 200_000., 300_000.])
    m = regression_metrics(y, y.copy())
    assert m['r2'] == pytest.approx(1.0)
    assert m['mae'] == pytest.approx(0.0)
    assert m['rmse'] == pytest.approx(0.0)

    """Hand-computed: pred = actual + 10k on every row.
    y = [100k, 200k, 300k], pred = [110k, 210k, 310k]
    residuals: [-10k, -10k, -10k] (actual - pred)
      MSE  = 1e8            -> RMSE = 10,000
      MAE  = 10,000
      R2   = 1 - MSE/Var(y) = 1 - 1e8/(2/3*1e10) = 1 - 0.015 = 0.985
      MAPE = (10k/100k + 10k/200k + 10k/300k)/3 = (0.10+0.05+0.0333)/3
           = 0.0611 -> 6.11%
    """
    y = np.array([100_000., 200_000., 300_000.])
    p = np.array([110_000., 210_000., 310_000.])
    m = regression_metrics(y, p)
    assert m['mae'] == pytest.approx(10_000.0)
    assert m['rmse'] == pytest.approx(10_000.0)
    assert m['mse'] == pytest.approx(1e8)
    assert m['r2'] == pytest.approx(1 - 1e8 / (2/3 * 1e10))
    assert m['mape'] == pytest.approx((0.10 + 0.05 + 0.1/3) / 3 * 100)


def test_regression_metrics_log_scale_inverts():
    """With log_scale=True, USD-scale metrics are computed after expm1."""
    y_log = np.log1p(np.array([100_000., 250_000.]))
    # perfect prediction in log space == perfect in USD space
    m = regression_metrics(y_log, y_log.copy(), log_scale=True)
    assert m['r2'] == pytest.approx(1.0)
    assert m['mae'] == pytest.approx(0.0)
    assert m['log_rmse'] == pytest.approx(0.0)
    # a constant +0.1 log error translates to ~10.5% price error
    m2 = regression_metrics(y_log, y_log + 0.1, log_scale=True)
    assert m2['mape'] == pytest.approx(10.5, abs=0.3)


def test_coefficient_table(trained_bundle):
    model, pre = trained_bundle['model'], trained_bundle['preproc']
    t = coefficient_table(model, pre, n=10)
    assert list(t.columns) == ['feature', 'coef', 'abs_coef', 'polarity']
    assert len(t) == 10
    # polarity matches the sign of the coefficient
    assert (t.loc[t['coef'] > 0, 'polarity'] == 'positive').all()
    assert (t.loc[t['coef'] < 0, 'polarity'] == 'negative').all()
    assert t['abs_coef'].is_monotonic_decreasing


def test_multicollinearity_flags_known_pair():
    # x2 = 2*x1 exactly -> r = 1.0 -> flagged
    x1 = np.linspace(0, 10, 50)
    X = pd.DataFrame({'x1': x1, 'x2': 2 * x1, 'x3': np.linspace(10, 0, 50)})
    corr = multicollinearity_check(X)
    flagged = corr.attrs['flagged_pairs']
    pair = {(r['a'], r['b']) for _, r in flagged.iterrows()}
    assert ('x1', 'x2') in pair or ('x2', 'x1') in pair
    assert flagged.loc[flagged['a'] == 'x1', 'corr'].abs().max() >= 0.99


def test_plots(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.normal(200_000, 50_000, 100)
    p = y + rng.normal(0, 20_000, 100)
    assert plot_actual_vs_predicted(y, p, tmp_path / 'avp.png').exists()
    assert plot_residuals(y, p, tmp_path / 'res.png').exists()
    assert plot_target_distribution(pd.Series(y), tmp_path / 'dist.png').exists()
