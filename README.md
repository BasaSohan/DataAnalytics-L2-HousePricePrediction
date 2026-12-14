# Task 5 — End-to-End House Price Prediction System

Oasis Infobyte Data Analytics internship, Level 2, Task 5. Predicts residential
sale prices from property characteristics using the **Ames, Iowa – House Sales**
dataset (Kaggle) with a leakage-safe Scikit-learn pipeline.

## Dataset

| | |
|---|---|
| **Name** | Ames, Iowa – House Sales (Kaggle) |
| **Rows × cols** | 2,930 × 82 (verified on load; 0 duplicate rows) |
| **Target** | `saleprice` — final sale price in **USD** (median $160,000; mean $180,796; max $755,000; skew 1.74 → right-skewed) |
| **Coverage** | Properties sold 2006–2007 in Ames, Iowa (reference year 2007) |
| **Source** | https://www.kaggle.com/datasets/deborahfjames/ames-iowa-house-sales — a re-scaled subset of the classic "Ames Housing" dataset (M. S. Miller; original data from Ames tax assessor records) |
| **License** | Kaggle dataset terms (educational/competitive use) |
| **Local copy** | `data/raw/ames_housing_train.parquet` |

Feature meanings follow the standard Ames data dictionary: 38 numeric
measurements (`lot_area`, `gr_liv_area`, `overall_qual`, `year_built`, …) and
39 categoricals (`neighborhood`, `kitchen_qual`, `garage_type`, …). 15,749
cells are missing, and **most missingness means "the property has no such
feature"** (no garage / pool / alley / fence) rather than an unknown value —
see §3 of the notebook for the absence-vs-unknown analysis.

## Leakage discipline (hard requirement)

> *Use a Scikit-learn Pipeline and ColumnTransformer to prevent preprocessing leakage.*

- `src/data_preprocessing.py` defines a single `HousePreprocessor`
  (sklearn `BaseEstimator`/`TransformerMixin`) wrapping a `ColumnTransformer`:
  numeric branch = median impute → standard scale; categorical branch =
  one-hot with `handle_unknown='ignore'`. It is fitted **on the train split
  only** and embedded as the first step of every `Pipeline`.
- Absence indicators (`has_<col>`) are computed from the raw NA mask
  **before** imputation, so "no garage" stays model-visible.
- Hyperparameter tuning (Ridge/Lasso `alpha`) runs via 5-fold `GridSearchCV`
  **on train only**; the 80/20 test split (586 rows) is touched exactly once,
  for the final metrics.
  `tests/test_preprocessing.py::test_preprocessor_leak_free_vocab` asserts the
  one-hot domain never grows from test data.
- The target itself is listed in `DROP_COLS`, so it can never leak into the
  feature frame.

## Results (computed, not estimated)

Produced by executing `notebooks/house_price_prediction.ipynb` end-to-end
(23 code cells, 0 errors); also in `data/processed/model_comparison.csv` and
`outputs/reports/house_price_analysis.html`.

**Test-split metrics (USD scale; test used exactly once):**

| model | MAE | RMSE | MAPE | R² |
|---|---|---|---|---|
| **ridge (α=100)** | **$15,805** | **$33,685** | **8.33%** | **0.8585** |
| lasso (α=0.001) | $15,929 | $34,424 | 8.37% | 0.8522 |
| linear_regression (baseline) | $14,662 | $43,093 | 8.26% | 0.7684 |

**5-fold CV on train (log1p scale):** ridge RMSE 0.1513 / R² 0.8577;
lasso 0.1512 / 0.8580; linear 0.2091 / 0.7283. Ridge α=100 chosen as best
(highest test R², lasso within noise).

Working target is `log1p(saleprice)` (justified by skew 1.74 in §2 of the
notebook); all reported dollar metrics are back-transformed with `expm1`, so
they are the errors a buyer would actually see.

**Interpretation caveat (hard requirement):** the coefficient analysis
(§12 of the notebook, "Top coefficients" section of the HTML report) ranks
*associations in the training sample* of a **regularised** model — Ridge
shrinks and Lasso zeroes coefficients, and scaled one-hot weights are not
marginal effects. **No claim is made that any feature causes higher prices**;
for causal questions a counterfactual design would be required.

Multicollinearity: numeric area fields are strongly inter-correlated
(`gr_liv_area` ↔ `total_sf` and the garage/basement families) — the reason
regularised models beat plain OLS here. Prediction intervals come from
quantile regression (5/25/75/95) with the Chernozhukov–Fernández-Val–Galichon
(2010) rearrangement to prevent quantile crossing; the 5–95% band covered
**86.9%** of true test prices (nominal 90%).

## Repository layout

```
DataAnalytics-L2-HousePricePrediction/
├── app.py                    # Streamlit prediction app (uses src/predict.py)
├── README.md
├── requirements.txt
├── config/settings.py        # all paths, dataset metadata, alpha grids
├── data/
│   ├── raw/                  # ames_housing_train.parquet (gitignored)
│   └── processed/            # houses_processed.csv, model_comparison.csv
├── notebooks/
│   └── house_price_prediction.ipynb   # executed end-to-end, 41 cells
├── outputs/
│   ├── figures/              # 8 PNGs (target dist, CV, residuals, intervals…)
│   └── reports/house_price_analysis.html  # self-contained HTML report
├── models/house_price_model.joblib      # pipeline + preprocessor + meta
├── scripts/build_notebook.py            # programmatic notebook builder
├── src/
│   ├── data_preprocessing.py  # load, profile, missing report, HousePreprocessor
│   ├── feature_engineering.py # stateless derived features, log_target
│   ├── model_training.py      # pipelines, GridSearchCV, CV, quantile intervals
│   ├── evaluation.py          # metrics, plots, coefficient table, HTML report
│   └── predict.py             # PricePredictor + strict input validation
└── tests/                     # 29 pytest tests (validation, leakage, parity)
```

## How to run

```bash
cd DataAnalytics-L2-HousePricePrediction
uv venv .venv && . .venv/bin/activate && uv pip install -r requirements.txt
```

The raw dataset lives at `data/raw/ames_housing_train.parquet`
(`data/raw/` is gitignored — download it once; a public mirror is
`cloderic/ames_iowa_housing`, file `0000.parquet`, on HuggingFace).

Tests (input validation, leakage-free encoding, train/serve parity, metrics):

```bash
.venv/bin/python -m pytest tests/ -v
```

Notebook (rebuild + execute end-to-end; regenerates figures, report, model):

```bash
.venv/bin/python scripts/build_notebook.py
.venv/bin/python -m ipykernel install --user --name oibsip-l2
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/house_price_prediction.ipynb --kernel oibsip-l2
```

CLI prediction (worked examples + rejected-input demo):

```bash
.venv/bin/python src/predict.py
```

Interactive app:

```bash
.venv/bin/streamlit run app.py
```

## Input validation

`src/predict.py::validate_input` rejects: non-dict payloads, missing required
fields, non-numeric / non-finite numerics, out-of-range values
(`overall_qual` ∉ [1,10], `year_built` < 1770, absurd areas), empty
categoricals, and categories never seen in training (`PredictionInputError`
carries a per-field reason map). The Streamlit app surfaces these per field;
`tests/test_predict.py` covers all rejection paths plus a **train/serve
parity** assertion (the serving path reproduces `pipeline.predict` exactly).
