"""
Prediction interface for the house-price model, with strict input validation.

`PricePredictor` wraps the saved {pipeline, preprocessor, meta} bundle and
exposes `predict(features_dict)` -> USD price + prediction interval (when the
quantile models were saved). Validation rejects:
  - non-mapping input
  - missing required features (a curated minimal schema)
  - non-numeric values in numeric fields
  - out-of-domain categorical values (allowed set learned at train time)
  - negative / non-finite values
All rejections raise `PredictionInputError` with a machine-readable field
list — the app catches it and shows the user exactly what to fix.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the module importable both as a library and as `python src/predict.py`.
for _p in (Path(__file__).resolve().parents[1],
           Path(__file__).resolve().parents[1] / 'src'):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import numpy as np
import pandas as pd

from config.settings import MODEL_BUNDLE_PATH
from model_training import load_bundle


class PredictionInputError(ValueError):
    """Raised for any invalid prediction input; `.fields` lists the problems."""

    def __init__(self, message: str, fields: dict):
        super().__init__(message)
        self.fields = fields  # {feature_name: reason}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

REQUIRED_NUMERIC = {
    'lot_area': (0, 5_000_000),
    'gr_liv_area': (0, 20_000),
    'total_bsmt_sf': (0, 20_000),
    'overall_qual': (1, 10),
    'year_built': (1770, 2020),
}
REQUIRED_CATEGORICAL = ['neighborhood', 'heating', 'kitchen_qual']


def validate_input(features: dict, allowed_categorical_domains: dict = None) -> dict:
    """
    Validate a candidate feature dict. Returns the cleaned dict (coerced to
    floats / strings) on success; raises PredictionInputError with a per-field
    problem map on failure.
    """
    if not isinstance(features, dict):
        raise PredictionInputError(
            'input must be a dict of feature -> value', {'input': 'not a dict'})

    problems: dict = {}
    cleaned: dict = {}

    # -- required numerics ---------------------------------------------------
    for col, (lo, hi) in REQUIRED_NUMERIC.items():
        if col not in features:
            problems[col] = 'missing required feature'
            continue
        v = features[col]
        try:
            fv = float(v)
        except (TypeError, ValueError):
            problems[col] = f'not a number ({v!r})'
            continue
        if not np.isfinite(fv):
            problems[col] = 'not a finite number'
        elif fv < lo or fv > hi:
            problems[col] = f'out of plausible range [{lo}, {hi}] (got {fv})'
        else:
            cleaned[col] = fv

    # -- required categoricals ---------------------------------------------
    for col in REQUIRED_CATEGORICAL:
        if col not in features:
            problems[col] = 'missing required feature'
            continue
        v = str(features[col]).strip()
        if not v or v.lower() in ('nan', 'na', 'none'):
            problems[col] = 'empty / NA value'
        elif allowed_categorical_domains and col in allowed_categorical_domains \
                and v not in allowed_categorical_domains[col]:
            problems[col] = (f'unseen value {v!r} (allowed: '
                             f'{sorted(allowed_categorical_domains[col])[:6]}…')
        else:
            cleaned[col] = v

    # -- any extra numeric-looking fields get coerced; junk types flagged ----
    for col, v in features.items():
        if col in cleaned or col in problems:
            continue
        if isinstance(v, (int, float, np.integer, np.floating)):
            if np.isfinite(v):
                cleaned[col] = float(v)
        elif isinstance(v, str) and v.strip():
            cleaned[col] = v.strip()
        elif v is None:
            pass  # optional feature absent -> handled as NA downstream
        else:
            problems[col] = f'unsupported type {type(v).__name__}'

    if problems:
        raise PredictionInputError(
            f'{len(problems)} field(s) failed validation', problems)
    return cleaned


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------

class PricePredictor:
    """Load the saved bundle; predict prices on the exact training pipeline."""

    def __init__(self, model_path: Path = None,
                 quantile_models: dict = None):
        payload = load_bundle(model_path or MODEL_BUNDLE_PATH)
        self.pipeline = payload['pipeline']
        self.preprocessor = payload['preprocessor']
        self.meta = payload.get('meta', {})
        self._cat_domains = self._allowed_categorical_domains()
        self._quantile_models = quantile_models or {}

    # -- helpers -------------------------------------------------------------
    def _feature_columns(self) -> list:
        """The raw input columns the pipeline's preproc expects."""
        preproc = self.preprocessor
        return [c for c in preproc._numeric_cols_ + preproc._categorical_cols_]

    def _allowed_categorical_domains(self) -> dict:
        """Categories seen at TRAIN time, per column (from the OHE domain)."""
        ohe = self.preprocessor._ohe_
        cats = self.preprocessor._categorical_cols_
        domains = {}
        if hasattr(ohe, 'categories_'):
            for i, c in enumerate(cats):
                domains[c] = set(str(v) for v in ohe.categories_[i]
                                  if str(v) != 'MISSING')
        return domains

    def _row_frame(self, features: dict) -> pd.DataFrame:
        """Build a one-row DataFrame on the expected input columns (NA-safe)."""
        cols = self._feature_columns()
        row = {c: features.get(c) for c in cols}
        return pd.DataFrame([row])

    # -- API -----------------------------------------------------------------
    def predict(self, features: dict, with_interval: bool = True) -> dict:
        """
        features: raw property features (numeric fields + categorical labels).
        Returns {'price_usd', 'interval_usd': {lo, hi}, 'n_features_used',
                 'validated': True} — or raises PredictionInputError.
        """
        cleaned = validate_input(features, self._cat_domains)
        row = self._row_frame(cleaned)
        pred_log = float(self.pipeline.predict(row)[0])
        price = float(np.expm1(pred_log))

        interval = None
        if with_interval and self._quantile_models:
            lo = float(self._quantile_models[0.05].predict(row)[0])
            hi = float(self._quantile_models[0.95].predict(row)[0])
            interval = {'p05': float(np.expm1(lo)), 'p95': float(np.expm1(hi))}

        return {
            'price_usd': price,
            'interval_usd': interval,
            'n_features_used': int(len([k for k in cleaned
                                       if k in row.columns])),
            'validated': True,
        }

    def predict_batch(self, rows: list) -> pd.DataFrame:
        """Validate + predict many rows; invalid rows get an error column."""
        out = []
        for f in rows:
            try:
                r = self.predict(f, with_interval=False)
                out.append({'price_usd': r['price_usd'], 'error': ''})
            except PredictionInputError as e:
                out.append({'price_usd': np.nan,
                            'error': '; '.join(f'{k}: {v}' for k, v in e.fields.items())})
        return pd.DataFrame(out)

    def example_inputs(self) -> list:
        """A couple of plausible property dicts for demos/tests."""
        return [
            {'lot_area': 8450, 'gr_liv_area': 1710, 'total_bsmt_sf': 500,
             'overall_qual': 7, 'year_built': 2002,
             'neighborhood': 'NAmes', 'heating': 'GasA',
             'kitchen_qual': 'Gd', 'full_bath': 2, 'bedroom_abvgr': 4,
             'garage_cars': 2},
            {'lot_area': 12000, 'gr_liv_area': 2600, 'total_bsmt_sf': 900,
             'overall_qual': 8, 'year_built': 2005,
             'neighborhood': 'NAmes', 'heating': 'GasA',
             'kitchen_qual': 'Ex', 'full_bath': 3, 'bedroom_abvgr': 5,
             'garage_cars': 3},
        ]


def build_demo_rows() -> list:
    p = PricePredictor()
    return p.example_inputs()


if __name__ == '__main__':
    p = PricePredictor()
    print('=== valid examples ===')
    for ex in p.example_inputs():
        r = p.predict(ex)
        iv = r['interval_usd']
        ivs = f'  5–95%: ${iv["p05"]:,.0f}–${iv["p95"]:,.0f}' if iv else ''
        print(f'${r["price_usd"]:,.0f}{ivs}  <- {ex["neighborhood"]} '
              f'{ex["gr_liv_area"]} sqft')

    print('\n=== validation demo (all rejected) ===')
    for bad in [
        {},                                                    # missing everything
        {'lot_area': 'abc'},                                   # non-numeric
        {'lot_area': -5, 'gr_liv_area': 1000, 'overall_qual': 7,
         'year_built': 2000, 'neighborhood': 'NAmes',
         'heating': 'GasA', 'kitchen_qual': 'Gd'},            # out of range
        {'lot_area': 5000, 'gr_liv_area': 1200, 'overall_qual': 7,
         'year_built': 2000, 'neighborhood': 'NOT_A_HOOD',    # unseen cat
         'heating': 'GasA', 'kitchen_qual': 'Gd'},
    ]:
        try:
            p.predict(bad, with_interval=False)
            print('ACCEPTED (unexpected!):', bad)
        except PredictionInputError as e:
            print(f'rejected: {e.fields}')
