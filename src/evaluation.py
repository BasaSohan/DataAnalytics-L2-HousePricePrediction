"""
Evaluation, diagnostics, and reporting for house-price regression.

Every number produced here is computed from the model's actual predictions —
nothing is hard-coded. Note on interpretation:
- Coefficients on regularised / OHE / scaled features are *associations* in
  the training sample, NOT causal claims. The report and notebook say so
  explicitly, and no coefficient alone is cited as "causing" price changes.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score)

from config.settings import FIGURES_DIR, HTML_REPORT_PATH, TARGET

sns.set_style('whitegrid')


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                       log_scale: bool = False) -> dict:
    """MSE / RMSE / MAE / R2. If `log_scale`, USD-scale metrics are computed
    by expm1-ing both sides (the actual price errors a buyer cares about)."""
    if log_scale:
        yt_usd = np.expm1(np.asarray(y_true, dtype=float))
        yp_usd = np.expm1(np.asarray(y_pred, dtype=float))
    else:
        yt_usd = np.asarray(y_true, dtype=float)
        yp_usd = np.asarray(y_pred, dtype=float)

    m = {
        'mae': float(mean_absolute_error(yt_usd, yp_usd)),
        'rmse': float(np.sqrt(mean_squared_error(yt_usd, yp_usd))),
        'mse': float(mean_squared_error(yt_usd, yp_usd)),
        'r2': float(r2_score(yt_usd, yp_usd)),
        'mape': float(np.mean(np.abs((yt_usd - yp_usd) / np.maximum(yt_usd, 1e-9))) * 100),
    }
    if log_scale:
        m['log_rmse'] = float(np.sqrt(mean_squared_error(
            np.log1p(yt_usd), np.log1p(yp_usd))))
    return m


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_target_distribution(y: pd.Series, path: Path) -> Path:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(y, bins=40, ax=ax[0], color='#1f77b4')
    ax[0].set_title(f'{TARGET} distribution (right-skewed)')
    ax[0].axvline(y.median(), color='red', ls='--', label='median')
    ax[0].legend()
    sns.histplot(np.log1p(y), bins=40, ax=ax[1], color='#2ca02c')
    ax[1].set_title('log1p(target) — near-normal')
    ax[1].set_xlabel('log1p(saleprice)')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray,
                             path: Path, model_name: str = 'model') -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.scatter(y_true, y_pred, s=12, alpha=0.35, color='#1f77b4')
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, 'r--', lw=1.2, label='perfect prediction')
    ax.set_xlabel('Actual price (USD)')
    ax.set_ylabel('Predicted price (USD)')
    ax.set_title(f'Actual vs Predicted — {model_name}')
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, path: Path,
                   model_name: str = 'model') -> Path:
    resid = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    ax.scatter(y_pred, resid, s=10, alpha=0.3, color='#1f77b4')
    ax.axhline(0, color='r', lw=1)
    ax.set_xlabel('Predicted price'); ax.set_ylabel('Residual (actual − pred)')
    ax.set_title('Residuals vs predicted (should look like horizontal noise)')

    ax = axes[1]
    sns.histplot(resid, bins=50, ax=ax, color='#ff7f0e')
    ax.set_title('Residual distribution')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_coefficients(coef_df: pd.DataFrame, n: int = 25,
                      path: Path = None) -> Path:
    top = coef_df.reindex(coef_df['coef'].abs().sort_values(
        ascending=False).index).head(n)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.barh(top['feature'], top['coef'], color=['#d62728' if v < 0 else '#2ca02c'
                                                for v in top['coef']])
    ax.set_xlabel('standardised coefficient (log1p price / unit)')
    ax.set_title('Top feature weights (signed — red = negative association)')
    ax.axvline(0, color='k', lw=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    return path


def plot_multicollinearity(corr: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, cmap='RdYlBu_r', center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, ax=ax, cbar_kws={'shrink': 0.8})
    ax.set_title('Multicollinearity — pairwise Pearson correlation among numeric features')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_cv_comparison(cv_results: dict, path: Path) -> Path:
    """cv_results: {model: {'cv_rmse_folds': [...]}} — box plots of fold RMSEs."""
    rows = []
    for name, res in cv_results.items():
        for f in res['cv_rmse_folds']:
            rows.append({'model': name, 'fold_rmse': f})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.boxplot(data=df, x='model', y='fold_rmse', ax=ax)
    ax.set_title('5-fold CV RMSE per model (train only)')
    ax.set_ylabel('RMSE (log1p scale)')
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_intervals(y_true: np.ndarray, intervals: pd.DataFrame, path: Path,
                   model_name: str = 'model') -> Path:
    """Stacked interval plot: point estimate + 5/95 percentile band."""
    y_true = np.asarray(y_true, dtype=float)  # ndarray, never a labeled Series
    q05, q95 = intervals[0.05], intervals[0.95]
    mid = intervals.get(0.5, (q05 + q95) / 2)
    pred_mid = np.expm1(mid.to_numpy())
    pred_true = np.expm1(y_true)  # already log-transformed, expm1 gives USD

    fig, ax = plt.subplots(figsize=(8, 5))
    # Sort by actual price for a clean visual
    order = np.argsort(y_true)
    y_sorted = y_true[order]
    lo_sorted = q05.to_numpy()[order]
    hi_sorted = q95.to_numpy()[order]
    mid_sorted = pred_mid[order]

    # Shade the interval band
    ax.fill_between(range(len(y_sorted)), lo_sorted, hi_sorted, alpha=0.3,
                    color='#1f77b4', label='5–95% interval')
    # Point estimate line
    ax.plot(range(len(y_sorted)), mid_sorted, 'b-', lw=1, alpha=0.7, label='point estimate')
    # Actuals line
    ax.scatter(range(len(y_sorted)), y_sorted, c='black', s=10, alpha=0.4, label='actual')

    ax.set_xlabel('test sample (sorted by actual price)')
    ax.set_ylabel('Predicted price (USD)')
    ax.set_title(f'Prediction Intervals — {model_name}')
    ax.legend(loc='upper right', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Coefficient & multicollinearity analysis
# ---------------------------------------------------------------------------

def coefficient_table(model, preproc, n: int = 30) -> pd.DataFrame:
    """
    Coefficients of the final (possibly regularised) model mapped back to
    feature names. For regularised models these are *shrinkage-biased*
    associations, not clean estimates — the report says exactly that.
    """
    est = model.named_steps['model']
    if hasattr(est, 'coef_'):
        coefs = est.coef_
    else:
        coefs = np.zeros(len(preproc))
    df = pd.DataFrame({'feature': preproc.column_names_, 'coef': coefs})
    df['abs_coef'] = df['coef'].abs()
    df = df.sort_values('abs_coef', ascending=False).reset_index(drop=True)
    df['polarity'] = np.where(df['coef'] > 0, 'positive',
                              np.where(df['coef'] < 0, 'negative', 'zero'))
    return df.head(n).reset_index(drop=True)


def multicollinearity_check(X_num: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix over the numeric columns; flag pairs > 0.7."""
    corr = X_num.corr()
    flagged = _flag_pairs(corr, threshold=0.7)
    corr.attrs['flagged_pairs'] = flagged
    return corr


def _flag_pairs(corr: pd.DataFrame, threshold: float = 0.7) -> pd.DataFrame:
    cols = corr.columns
    rows = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = corr.loc[cols[i], cols[j]]
            if abs(v) >= threshold:
                rows.append({'a': cols[i], 'b': cols[j], 'corr': round(v, 3)})
    return pd.DataFrame(rows).sort_values('corr', key=abs, ascending=False) \
        .reset_index(drop=True) if rows else pd.DataFrame(
            columns=['a', 'b', 'corr'])


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------

def _img_base64(p: Path) -> str:
    import base64
    return base64.b64encode(Path(p).read_bytes()).decode()


def generate_html_report(results: dict, cv_results: dict,
                        coeff_df: pd.DataFrame, corr: pd.DataFrame,
                        meta: dict = None,
                        figure_paths: dict = None,
                        out_path: Path = None) -> Path:
    """Self-contained HTML report; every number comes from the inputs."""
    from config.settings import HTML_REPORT_PATH
    meta = meta or {}
    figure_paths = figure_paths or {}
    out_path = out_path or HTML_REPORT_PATH
    flagged = corr.attrs.get('flagged_pairs', pd.DataFrame())

    best = max(results, key=lambda k: results[k]['r2'])

    figs = ''
    for name, p in figure_paths.items():
        if p and Path(p).exists():
            figs += (f'<div class="fig"><h4>{name.replace("_", " ").title()}</h4>'
                     f'<img src="data:image/png;base64,{_img_base64(p)}"/></div>')

    res_rows = ''.join(
        f"<tr><td>{n}</td><td>${r['mae']:,.0f}</td><td>${r['rmse']:,.0f}</td>"
        f"<td>{r['mape']:.1f}%</td><td>{r['r2']:.4f}</td></tr>"
        for n, r in results.items())

    cv_rows = ''.join(
        f"<tr><td>{n}</td><td>${r['cv_mae']:,.0f}</td><td>${r['cv_rmse']:,.0f}</td>"
        f"<td>{r['cv_r2']:.4f}</td></tr>"
        for n, r in cv_results.items())

    coef_rows = ''.join(
        f"<tr><td>{r['feature']}</td><td>{r['coef']:+.4f}</td>"
        f"<td>{r['polarity']}</td></tr>"
        for _, r in coeff_df.head(15).iterrows())

    flag_rows = ''.join(
        f"<tr><td>{r['a']}</td><td>{r['b']}</td><td>{r['corr']:+.2f}</td></tr>"
        for _, r in flagged.head(15).iterrows()) if len(flagged) else '<tr><td colspan="3">no pairs &ge; 0.7</td></tr>'

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>House Price Analysis</title>
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f5f6f8;color:#1a1a2e}}
.wrap{{max-width:1000px;margin:0 auto;padding:28px}}
h1{{margin:0 0 4px}} h2{{border-bottom:2px solid #d0d7de;padding-bottom:6px;margin-top:32px}}
h3{{margin-top:18px}}
.sub{{color:#57606a;margin-bottom:24px}}
.kpis{{display:flex;gap:14px;flex-wrap:wrap;margin:18px 0}}
.kpi{{background:#fff;border:1px solid #d8dee4;border-radius:10px;padding:14px 18px;min-width:160px}}
.kpi .v{{font-size:22px;font-weight:700}} .kpi .l{{color:#57606a;font-size:11px;text-transform:uppercase;letter-spacing:.04em}}
table{{border-collapse:collapse;width:100%;background:#fff;font-size:14px;margin:8px 0}}
th,td{{padding:8px 10px;border:1px solid #d8dee4;text-align:left}} th{{background:#eef1f4}}
.fig{{background:#fff;border:1px solid #d8dee4;border-radius:10px;padding:14px;margin:12px 0}}
.fig img{{max-width:100%;border-radius:6px}}
.note{{background:#fff;border-left:4px solid #1f6feb;margin:10px 0;padding:10px 16px;border-radius:0 8px 8px 0;color:#333}}
</style></head><body><div class="wrap">
<h1>House Price Prediction — Analysis Report</h1>
<div class="sub">{meta.get('dataset','')} &mdash; generated {meta.get('generated','')}</div>
<div class="kpis">
<div class="kpi"><div class="v">{results[best]['r2']:.4f}</div><div class="l">Best R&sup2; ({best})</div></div>
<div class="kpi"><div class="v">${results[best]['mae']:,.0f}</div><div class="l">Best MAE</div></div>
<div class="kpi"><div class="v">${results[best]['rmse']:,.0f}</div><div class="l">Best RMSE</div></div>
<div class="kpi"><div class="v">{meta.get('n_train','&mdash;'):,}</div><div class="l">Train rows</div></div>
</div>
<h2>Model comparison — test split (single use)</h2>
<table><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>MAPE</th><th>R&sup2;</th></tr>{res_rows}</table>
<h2>Cross-validation — 5-fold on train only</h2>
<table><tr><th>Model</th><th>CV MAE</th><th>CV RMSE</th><th>CV R&sup2;</th></tr>{cv_rows}</table>
<h2>Top coefficients (association, not causation)</h2>
<div class="note">These are standardised weights of a <b>regularised</b> model.
A non-zero coefficient means the feature was <i>associated</i> with price in the
training sample — it does <b>not</b> establish that changing the feature causes a
price change. Omitted features (Lasso) and shrunken ones (Ridge) are expected.</div>
<table><tr><th>Feature</th><th>Coefficient</th><th>Polarity</th></tr>{coef_rows}</table>
<h2>Multicollinearity (numeric features, |r| &ge; 0.7)</h2>
<table><tr><th>Feature A</th><th>Feature B</th><th>Pearson r</th></tr>{flag_rows}</table>
<h2>Figures</h2>
{figs}
<h2>Methodology &amp; leakage notes</h2>
<div class="note">{meta.get('notes','')}</div>
</div></body></html>"""
    out_path.write_text(html)
    return out_path
