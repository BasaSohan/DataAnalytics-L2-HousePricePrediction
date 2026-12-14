"""
Feature engineering for house-price prediction.

Design principle (leakage-safe):
- `make_engineered_features` produces *stateless* derived columns purely from
  a row's own input values (area sums, age, quality scores, ratios). It never
  reads the target and never fits on data, so it is safe to apply to train,
  validation, test, and live predictions alike — no fit/transform split.
- `prepare_features` = drop identifiers/sale cols -> engineer -> (optionally)
  target-transform. The numeric/categorical handling (imputation, OHE, scale)
  happens afterwards in `HousePreprocessor`, which is the only piece with
  fit-time state.
- `log_target` wraps the target for the working regression target
  (saleprice is right-skewed; log1p is justified in the notebook).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import DATASET
from data_preprocessing import drop_identifiers_and_sale

REF_YEAR = DATASET.get('reference_year', 2007)

# Ordonal quality ladders seen in the data, mapped to a 0..1-ish score so the
# model gets a monotone numeric signal instead of ~5 dummies per quality trait.
QUALITY_SCORE = {
    'Ex': 4, 'Gd': 3, 'TA': 2, 'Fa': 1, 'Po': 0,
    'GLQ': 4, 'ALQ': 3, 'BLQ': 2, 'Rec': 1, 'LwQ': 0, 'Unf': -1,
    'Y': 1, 'N': 0,
}


def _quality_score(series: pd.Series) -> pd.Series:
    """Map an ordinal quality column to its numeric score (NA -> NaN kept)."""
    return series.map(QUALITY_SCORE)


def _num(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    """Numeric column as float with 0 for missing values; returns a
    constant-`default` Series when the column itself is absent (synthetic /
    partial inputs)."""
    if col in df.columns:
        return pd.to_numeric(df[col], errors='coerce').fillna(default)
    return pd.Series(default, index=df.index, dtype=float)


def make_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived, stateless features. Input df is not mutated."""
    out = df.copy()

    # --- area / size composites -------------------------------------------
    out['total_porch_sf'] = (_num(out, 'open_porch_sf')
                             + _num(out, 'enclosed_porch')
                             + _num(out, '3ssn_porch')
                             + _num(out, 'screen_porch'))

    total_bath = (_num(out, 'full_bath') * 1.0
                  + _num(out, 'half_bath') * 0.5
                  + _num(out, 'bsmt_full_bath') * 1.0
                  + _num(out, 'bsmt_half_bath') * 0.5)
    out['total_bath'] = total_bath

    out['total_sf'] = _num(out, 'gr_liv_area') + _num(out, 'total_bsmt_sf')

    # --- age ----------------------------------------------------------------
    out['house_age'] = np.clip(REF_YEAR - _num(out, 'year_built', REF_YEAR), 0, 120)
    out['remod_age'] = np.clip(REF_YEAR - _num(out, 'year_remod_add', REF_YEAR), 0, 120)
    out['is_remodeled'] = (_num(out, 'year_remod_add', REF_YEAR)
                           >= _num(out, 'year_built', REF_YEAR)).astype(int)
    out['garage_age'] = np.clip(REF_YEAR - _num(out, 'garage_yr_blt', REF_YEAR), 0, 120)

    # --- quality aggregates -------------------------------------------------
    qual_cols = ['exter_qual', 'kitchen_qual', 'garage_qual', 'bsmt_qual',
                 'heating_qc', 'garage_finish', 'bsmtfin_type_1', 'fireplace_qu']
    score_cols = {c: _quality_score(out[c].astype(object))
                  for c in qual_cols if c in out.columns}
    if score_cols:
        scores = pd.DataFrame(score_cols)
        out['quality_mean'] = scores.mean(axis=1)      # NaN where all are NaN
        out['quality_max'] = scores.max(axis=1)
    else:
        out['quality_mean'] = np.nan
        out['quality_max'] = np.nan

    out['overall_qc'] = (_num(out, 'overall_qual') * 10
                         + _num(out, 'overall_cond'))

    # --- ratios / interactions ---------------------------------------------
    garage_cars = _num(out, 'garage_cars')
    bedroom = _num(out, 'bedroom_abvgr')
    lot_area = _num(out, 'lot_area')
    out['garage_per_car'] = np.where(garage_cars > 0,
                                     _num(out, 'garage_area') / garage_cars.where(garage_cars > 0, 1), 0.0)
    out['bed_bath_ratio'] = np.where(bedroom > 0,
                                     total_bath / bedroom.where(bedroom > 0, 1), 0.0)
    out['liv_area_per_lot'] = np.where(lot_area > 0,
                                       _num(out, 'gr_liv_area') / lot_area.where(lot_area > 0, 1), 0.0)
    out['has_pool'] = (_num(out, 'pool_area') > 0).astype(int)
    out['has_fplc'] = (_num(out, 'fireplaces') > 0).astype(int)

    return out

    return out


def prepare_features(df: pd.DataFrame, engineer: bool = True) -> pd.DataFrame:
    """Drop unusable columns, then engineer. Stateless — safe on any split."""
    out = drop_identifiers_and_sale(df)
    if engineer:
        out = make_engineered_features(out)
    return out


def log_target(series: pd.Series, invert: bool = False):
    """log1p-transform the price target (or invert it back to USD)."""
    s = series.astype(float)
    return np.expm1(s) if invert else np.log1p(s)
