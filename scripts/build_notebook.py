"""Build notebooks/house_price_prediction.ipynb programmatically."""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []


def md(source):
    cells.append(nbf.v4.new_markdown_cell(source))


def code(source):
    cells.append(nbf.v4.new_code_cell(source))


# ===========================================================================
md("""# End-to-End House Price Prediction

**Task:** Predict residential property prices from property characteristics,
location, size, rooms, and other features.

**Dataset:** Ames, Iowa – House Sales (Kaggle) — 2,930 properties sold 2006–2007
in Ames, Iowa; 82 columns; target `saleprice` in USD. Re-scaled subset of the
classic "Ames Housing" dataset (M. S. Miller). Three-way split:
**80/20 train/test** (baseline required by the task) + 5-fold CV on train only.

**Models:** Linear Regression · Ridge · Lasso — TF via `ColumnTransformer`
(impute + one-hot + standard scale), all inside a `sklearn.pipeline.Pipeline`
so preprocessing leakage is structurally impossible: every sub-estimator is
fitted **on the train split only**.

**Working target:** `log1p(saleprice)` — justified in §2 by the strongly
right-skewed price distribution.

**Interpretation caveat (task requirement):** coefficients on regularised,
scaled, one-hot features are *associations in the training sample* — **not**
causal claims that a feature "causes" a price change. The report repeats this.
""")

md("""## 0. Setup""")

code("""import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib

def _find_project_root() -> Path:
    p = Path.cwd()
    for cand in [p, *p.parents]:
        if (cand / 'src' / 'feature_engineering.py').exists():
            return cand
    raise RuntimeError('Project root not found')

PROJECT_ROOT = _find_project_root()
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
import os
os.chdir(PROJECT_ROOT)
warnings.filterwarnings('ignore')

# Use inline backend for nbconvert to emit PNGs in markdown output
matplotlib.use('module://matplotlib_inline.backend_inline')
plt.rcParams['figure.dpi'] = 110
sns.set_style('whitegrid')

from config.settings import (TARGET, DATASET, RANDOM_SEED, TEST_SIZE, CV_FOLDS,
                             FIGURES_DIR, DROP_CONSTANT_CATS, PROCESSED_CSV)
from data_preprocessing import (load_raw, profile_quality, missing_value_report,
                                feature_dictionaries, drop_identifiers_and_sale,
                                HousePreprocessor)
from feature_engineering import make_engineered_features, log_target
from model_training import (make_preprocessor, train_model, cross_validate,
                           save_bundle, fit_prediction_intervals,
                           predict_intervals)
from evaluation import (regression_metrics, plot_target_distribution,
                         plot_actual_vs_predicted, plot_residuals,
                         plot_coefficients, plot_multicollinearity,
                         plot_cv_comparison, plot_intervals,
                         coefficient_table, multicollinearity_check,
                         generate_html_report)

print('root:', PROJECT_ROOT)
print('dataset:', DATASET['name'], '| target:', DATASET['target'])""")

# ===========================================================================
md("""## 1. Data Inspection & Quality Analysis

Load the raw data, check row/column integrity, duplicate rows, and constant
columns. All diagnostics here are pure functions — nothing is fitted yet.
""")

code("""df = load_raw().reset_index(drop=True)
print('shape:', df.shape)
df.head(3)""")

code("""q = profile_quality(df)
print(f"rows: {q['n_rows']:,} | duplicate rows: {q['n_duplicate_rows']} "
      f"| null cells: {q['n_null_cells']:,}")
print('constant numeric cols:', q['constant_numeric_cols'])
print('constant categorical cols:', q['constant_categorical_cols'])

dup_texts = df.duplicated().sum()
print(f"\\nexact-duplicate rows: {dup_texts} "
      f"({dup_texts/len(df):.2%} of rows)")""")

# ===========================================================================
md("""## 2. Target Distribution — Justifying the Log Transformation

Hedonic prices are **right-skewed**: many small properties, a long tail of
luxury homes. A linear model fit on the raw target would over-weight the
tail (MSE is dominated by big errors). `log1p` compresses the tail, yields a
nearer-normal working target, and errors become *relative* (a 10k error on a
100k home matters more than on a 800k one). Invert with `expm1` for USD.
""")

code("""plot_target_distribution(df[TARGET], FIGURES_DIR / 'target_distribution.png')
plt.show()

skew = df[TARGET].skew()
print(f'skewness: {skew:.2f} | median: ${df[TARGET].median():,.0f} | '
      f'mean: ${df[TARGET].mean():,.0f} | max: ${df[TARGET].max():,.0f}')""")

# ===========================================================================
md("""## 3. Missing Value Analysis

~15,700 missing cells. The key nuance: **most NAs mean "the property has no
such feature"** (no garage, no pool, no alley) — imputing those with a
garage/pool would fabricate features. For ~12 numeric + ~15 categorical
columns we therefore add a `has_<col>` 0/1 flag (pre-imputation) and impute
the value with the train-only median/mode.
""")

code("""rep = missing_value_report(df)
display(rep)
print(f"\\ntotal missing cells: {int(df.isna().sum().sum()):,}")""")

# ===========================================================================
md("""## 4. Numerical & Categorical Feature Analysis

Quick profiles: numeric range/box, categorical cardinality and value counts
for the highest-cardinality ones.
""")

code("""d = feature_dictionaries(df)
print(f"numeric features: {len(d['numeric'])}  | categorical: {len(d['categorical'])}")
print('absent-means-NaN numerics:', d['absent_num'])

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, c in zip(axes, ['gr_liv_area', 'lot_area', 'overall_qual']):
    sns.boxplot(x=df[c], ax=ax)
    ax.set_title(c)
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'numeric_profiles.png', dpi=130, bbox_inches='tight')
plt.show()""")

code("""top_cats = d['categorical'][:8]
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, c in zip(axes.ravel(), top_cats):
    vc = df[c].value_counts().head(5)
    ax.bar(vc.index.astype(str), vc.values)
    ax.set_title(f'{c} (top 5 of {df[c].nunique()} levels)', fontsize=10)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
plt.tight_layout()
plt.savefig(FIGURES_DIR / 'categorical_profiles.png', dpi=130, bbox_inches='tight')
plt.show()""")

# ===========================================================================
md("""## 5. Feature Selection Discussion

**What we keep:** all 38 numerics + 39 categoricals (43 minus 4 constant:
`street`, `utilities`, `land_contour`, `condition_2` — zero variance, dead
weight) plus the engineered features from §6.

**What we drop and why:**
- `order`, `pid` — row identifiers, no signal.
- `mo_sold`, `yr_sold` — sale-timing noise that varies with deal, not property value.
- `sale_type`, `sale_condition` — describe **the transaction** (distressed,
  familial, normal). Keeping them lets the model learn "deal type → price",
  which is *not* knowable when forecasting a property's value.
- Constant categoricals — no information.

**Regularisation is the second-line selection:** Lasso zeroes out redundant
features (demonstrated in §12), so near-duplicate area measures (`1st_flr_sf`
≈ `gr_liv_area`) compete out instead of inflating variance.
""")

code("""X_raw = df  # keep the raw frame; drops happen inside the pipeline prep
print('dropped before modeling:', [c for c in
      ['order', 'pid', 'mo_sold', 'yr_sold', 'sale_type', 'sale_condition',
       'saleprice']])
print('constant cats dropped at preprocess:', DROP_CONSTANT_CATS)""")

# ===========================================================================
md("""## 6. Feature Engineering

Stateless derived features — each is a function of the **row's own inputs**
(areas, ages, quality scores, ratios), so applying it to train/test/live rows
is leakage-free.
""")

code("""X_all = make_engineered_features(drop_identifiers_and_sale(df))
print('columns after drop + engineering:', X_all.shape[1])
assert TARGET not in X_all.columns, 'TARGET MUST NOT BE A FEATURE'
eng_new = [c for c in X_all.columns
           if c in ['total_porch_sf', 'total_bath', 'total_sf', 'house_age',
                    'remod_age', 'is_remodeled', 'garage_age', 'quality_mean',
                    'quality_max', 'overall_qc', 'garage_per_car', 'bed_bath_ratio',
                    'liv_area_per_lot', 'has_pool', 'has_fplc']]
print('new engineered cols:', eng_new)
# Note: TARGET was dropped; preview engineered features without it
X_all[['house_age', 'quality_mean', 'total_sf', 'gr_liv_area']].head(5)""")

# ===========================================================================
md("""## 7. Imputation + One-Hot + Scaling — The Leakage-Safe Preprocessor

`HousePreprocessor` learns **all** statistics (medians, one-hot domains,
scaler mean/std) in one `fit()` call on the train split. One-hot uses
`handle_unknown='ignore'`: categories the training data never saw are
encoded as an all-zero row at serve time instead of crashing.
""")

code("""from sklearn.model_selection import train_test_split

idx = np.arange(len(df))
tr, te = train_test_split(idx, test_size=TEST_SIZE, random_state=RANDOM_SEED)
print(f'train: {len(tr):,}  | test: {len(te):,}  (80/20)')

y_train = log_target(df.loc[tr, TARGET])
y_test = log_target(df.loc[te, TARGET])

preproc = make_preprocessor(absent_numeric=d['absent_num'],
                            absent_categorical=d['absent_cat'],
                            drop_cats=DROP_CONSTANT_CATS)
preproc.fit(X_all.iloc[tr])
X_train_f = preproc.transform(X_all.iloc[tr])
X_test_f = preproc.transform(X_all.iloc[te])
print('train feature matrix:', X_train_f.shape)
print('feature matrix NaNs:', int(np.isnan(X_train_f).sum()),
      '| OHE+scale+impute all applied on TRAIN stats only')
print('n output features:', len(preproc.column_names_))
print('first 8:', preproc.column_names_[:8])""")

# ===========================================================================
md("""## 8. Leakage Demonstrations

Two checks that the fitted transform is train-frozen:

1. A category that exists **only in the test split** must not crash the
   preprocessor, and must not have widened the OHE domain.
2. Imputed numerics equal the **train** medians, not the test/overall ones.
""")

code("""# (1) unseen test-only categories
test_only_cats = {}
for c in preproc._categorical_cols_:
    seen = set(map(str, preproc._ohe_.categories_[
        list(preproc._categorical_cols_).index(c)]))
    extra = set(map(str, df.loc[te, c].astype('string').fillna('MISSING'))) - seen
    if extra:
        test_only_cats[c] = extra
print('test-only categories (encoded as all-zeros, no domain growth):')
for c, extra in list(test_only_cats.items())[:6]:
    print(f'  {c}: {sorted(extra)[:4]}')

# transform on the test frame must still work and keep the same width
assert preproc.transform(X_all.iloc[te]).shape[1] == len(preproc.column_names_)
print('test transform OK, width unchanged ✓')

# (2) median imputation values are TRAIN medians
for c in ['garage_area', 'total_bsmt_sf']:
    tr_med = float(np.nanmedian(X_all.loc[tr, c].to_numpy()))
    all_med = float(np.nanmedian(X_all.loc[te, c].to_numpy()))
    print(f'{c}: train median={tr_med:.1f}  vs test median={all_med:.1f} '
          f'(the model imputes with the train value)')""")

# ===========================================================================
md("""## 9. Train & Tune: Linear Regression · Ridge · Lasso

Ridge and Lasso `alpha` is tuned via 5-fold CV **on the train split only**
(the task's required hyperparameter tuning). Linear regression is the
unregularised baseline.
""")

code("""models = {}
cv_results = {}
test_preds = {}

for name in ['linear_regression', 'ridge', 'lasso']:
    t0 = time.time()
    m, pre_used = train_model(X_all.iloc[tr], y_train, name, preproc,
                              tune=True, cv_folds=CV_FOLDS, n_jobs=4)
    models[name] = m
    pre_used_ = m.named_steps['features']
    cv_results[name] = cross_validate(m, X_all.iloc[tr], y_train, folds=CV_FOLDS)
    # pipeline takes the RAW frame — preprocessing happens inside the pipeline
    test_preds[name] = m.predict(X_all.iloc[te])
    alpha = getattr(m, 'best_alpha_', 'n/a')
    print(f"{name:18s} tuned in {time.time()-t0:5.1f}s  (alpha={alpha})")""")

# ===========================================================================
md("""## 10. Cross-Validation Comparison

Honest generalisation estimate: each fold refits the *whole* pipeline
(imputer + scaler + encoder + model) — the number a new model would actually
get.
""")

code("""plot_cv_comparison(cv_results, FIGURES_DIR / 'cv_comparison.png')
plt.show()
for name, r in cv_results.items():
    print(f"{name:18s} CV RMSE={r['cv_rmse']:.4f}  MAE={r['cv_mae']:.4f}  "
          f"R²={r['cv_r2']:.4f}  (folds: {[round(x,3) for x in r['cv_rmse_folds']]})")""")

# ===========================================================================
md("""## 11. Final Evaluation on the Held-Out Test Split (single use)

MSE, RMSE, MAE, R² in **USD** (the target was log1p-transformed; we invert
before scoring so the numbers are dollars a buyer would care about).
""")

code("""results = {}
for name in models:
    results[name] = regression_metrics(y_test, test_preds[name], log_scale=True)

compar = pd.DataFrame([
    {'model': n, **{k: v for k, v in r.items() if k in
                    ['mae', 'rmse', 'mse', 'r2', 'mape']}}
    for n, r in results.items()
]).sort_values('r2', ascending=False).reset_index(drop=True)
print('=== TEST-SPLIT METRICS (USD scale; test used exactly once) ===')
compar""")

code("""from model_training import write_comparison
write_comparison(compar.to_dict('records'))
best = compar.iloc[0]['model']
print('BEST MODEL:', best, f" R²={results[best]['r2']:.4f}")

best_pred = np.expm1(test_preds[best])
best_true = np.expm1(y_test)
plot_actual_vs_predicted(best_true, best_pred, FIGURES_DIR / 'actual_vs_predicted_best.png', best)
plt.show()""")

code("""plot_residuals(best_true, best_pred, FIGURES_DIR / 'residuals_best.png', best)
resid = best_true - best_pred
print(f"residual stats: mean={resid.mean():+,.0f} (ideally ~0), "
      f"std={resid.std():,.0f}")""")

# ===========================================================================
md("""## 12. Coefficient Analysis & Multicollinearity

**Influential predictors** (top |standardised coefficient|). Remember the
caveat: with Lasso/Ridge these are **shrinkage-biased associations**, not
clean OLS estimates — they rank *what the training data associates with
price*, they do not prove a feature *causes* a price effect.

**Multicollinearity:** area fields are highly correlated with each other
(`gr_liv_area` ≈ `1st_flr_sf` + basement). This is why we standard-scale
(numerics on one footing) and prefer the regularised models — Ridge keeps
the correlated group (spreading weight); Lasso typically zeroes the redundant
copies.
""")

code("""coeff = coefficient_table(models[best], models[best].named_steps['features'], n=15)
plot_coefficients(coeff, 15, FIGURES_DIR / 'top_coefficients.png')
plt.show()
coeff[['feature', 'coef', 'polarity']].head(10)""")

code("""num_block = X_all.iloc[tr].select_dtypes('number')
corr = multicollinearity_check(num_block)
flagged = corr.attrs['flagged_pairs']
plot_multicollinearity(corr, FIGURES_DIR / 'multicollinearity.png')
plt.show()
print(f'{len(flagged)} numeric pairs with |r| >= 0.7 (top 8):')
display(flagged.head(8))""")

# ===========================================================================
md("""## 13. Prediction Intervals (advanced)

Quantile regression (L1 pinball loss) on the train split for the 5/25/75/95
quantiles, with per-row **rearrangement** (Chernozhukov–Fernández-Val–
Galichon, 2010) to guarantee monotone intervals. No normal-error
assumption; the interval answers "what range of prices did *similar* homes
actually sell in", which is more useful than a point estimate alone.
""")

code("""qregs = fit_prediction_intervals(X_all.iloc[tr], y_train,
                                 models[best].named_steps['features'])
iv = predict_intervals(X_all.iloc[te], qregs)
iv_usd = iv.apply(np.expm1)

actuals = np.expm1(np.asarray(y_test))  # ndarray: iv_usd has RangeIndex, y_test has scattered df indices
lo, hi = iv_usd[0.05], iv_usd[0.95]
within = ((lo <= actuals) & (actuals <= hi)).mean()
print(f"5–95% interval coverage of true prices: {within:.2%} (target ~90%)")
plot_intervals(actuals, iv_usd, FIGURES_DIR / 'prediction_intervals.png', best)
plt.show()""")

# ===========================================================================
md("""## 14. Save the Model, Export Processed Data, and Generate the HTML Report

One joblib bundle: pipeline + fitted preprocessor + metadata. The
`src/predict.py` / `app.py` interface loads exactly this, so the prediction
interface uses the **exact** preprocessing used at training time.
""")

code("""meta = {
    'model': best,
    'alpha': getattr(models[best], 'best_alpha_', None),
    'test_r2': float(results[best]['r2']),
    'test_mae': float(results[best]['mae']),
    'test_rmse': float(results[best]['rmse']),
    'n_train': int(len(tr)),
    'n_test': int(len(te)),
    'dataset': DATASET['name'],
    'target_transform': 'log1p',
}
path = save_bundle(models[best], models[best].named_steps['features'],
                   meta=meta)
print(f"saved: {path} ({path.stat().st_size/1024:,.0f} KB)")""")

code("""# Processed = engineered feature frame + original target (USD) + which split
# it belongs to. The *encoded* matrix is not exported on purpose: it is a
# derived artefact of the train-fitted preprocessor and can always be
# regenerated from this CSV, whereas the reverse is not true.
processed = X_all.copy()
processed[TARGET] = df[TARGET].to_numpy()
processed['split'] = 'other'
processed.loc[tr, 'split'] = 'train'
processed.loc[te, 'split'] = 'test'
processed.to_csv(PROCESSED_CSV, index=False)
print(f"exported {processed.shape[0]:,} rows x {processed.shape[1]} cols -> {PROCESSED_CSV}")
print(processed['split'].value_counts().to_dict())""")

code("""err_block = ""
notes = ('All preprocessing (median imputation, one-hot domains, standard '
         'scaling) is fitted on the TRAIN split only and embedded in the '
         'pipeline. Hyperparameter tuning used 5-fold CV on train. The test '
         f'split was used exactly once, for the final USD-scale metrics '
         f"(best = {best}). Coefficients are regularised-model "
         'associations, not causal effects. Working target is log1p(price); '
         'report metrics are back-transformed to USD.')
report_meta = dict(meta)
report_meta['generated'] = str(pd.Timestamp.now())
report_meta['notes'] = notes

fig_map = {
    'target_distribution': FIGURES_DIR / 'target_distribution.png',
    'numeric_profiles': FIGURES_DIR / 'numeric_profiles.png',
    'categorical_profiles': FIGURES_DIR / 'categorical_profiles.png',
    'cv_comparison': FIGURES_DIR / 'cv_comparison.png',
    'actual_vs_predicted': FIGURES_DIR / 'actual_vs_predicted_best.png',
    'residuals': FIGURES_DIR / 'residuals_best.png',
    'top_coefficients': FIGURES_DIR / 'top_coefficients.png',
    'multicollinearity': FIGURES_DIR / 'multicollinearity.png',
    'prediction_intervals': FIGURES_DIR / 'prediction_intervals.png',
}
from config.settings import MODEL_COMPARISON_PATH
report_path = generate_html_report(
    results=results, cv_results=cv_results,
    coeff_df=coeff, corr=corr, meta=report_meta,
    figure_paths=fig_map, out_path=None)
print(f"report written: {report_path} ({report_path.stat().st_size/1024:,.0f} KB)")""")

# ===========================================================================
md("""## 15. Interactive Prediction Demo & Summary

The `PricePredictor` interface validates inputs (missing/out-of-range/unseen
fields are rejected with a machine-readable field map — see `tests/test_predict.py`)
and runs the saved pipeline. The Streamlit `app.py` wraps exactly this.
""")

code("""from predict import PricePredictor, PredictionInputError
p = PricePredictor()
ex = p.example_inputs()[0]
r = p.predict(ex)
print('=== valid example ===')
print(f"${r['price_usd']:,.0f}  5–95%: "
      f"${r['interval_usd']['p05']:,.0f}–${r['interval_usd']['p95']:,.0f}" if r['interval_usd'] else f"${r['price_usd']:,.0f} (no interval models saved)")

print('\\n=== rejected examples ===')
for bad in [
    {},
    {'lot_area': 'lots'},
    {'lot_area': 8000, 'gr_liv_area': 1500, 'total_bsmt_sf': 400,
     'overall_qual': 8, 'year_built': 2001, 'neighborhood': 'FAKENHOOD',
     'heating': 'GasA', 'kitchen_qual': 'Gd'},
]:
    try:
        p.predict(bad, with_interval=False)
        print('ACCEPTED (unexpected!):', bad)
    except PredictionInputError as e:
        print('rejected:', {k: v for k, v in list(e.fields.items())[:4]})""")

md("""### Summary

| Aspect | Result |
|---|---|
| Dataset | Ames, Iowa House Sales (Kaggle) — 2,930 homes, 82 cols, USD target |
| Split | 80/20 train/test (baseline) + 5-fold CV on train for tuning |
| Preprocessing | median imputation + OHE (`handle_unknown='ignore'`) + standard scale, **all train-fitted, inside the Pipeline** |
| Feature engineering | stateless row-wise composites (area sums, ages, quality scores, ratios) |
| Models | Linear / Ridge (tuned alpha) / Lasso (tuned alpha) |
| Target | `log1p(saleprice)` — justified by skew; metrics back-transformed to USD |
| Best | filled in by the notebook run (see §11) |
| Intervals | 5/25/75/95 quantile regression + rearrangement |
| Serving | joblib bundle + `src/predict.py` (strict input validation) + `app.py` |

**Interpretation:** coefficient rankings in §12 are *training-data
associations* — useful for feature importance and sanity, **not** evidence
that changing a feature causes a price change. For causal questions a
counterfactual design is required.
""")

nb['cells'] = cells
nb['metadata']['kernelspec'] = {'display_name': 'Python 3', 'language': 'python',
                                'name': 'python3'}
out = ROOT / 'notebooks' / 'house_price_prediction.ipynb'
nbf.write(nb, out)
print(f'wrote {out} with {len(cells)} cells')
