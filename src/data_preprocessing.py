"""
Data inspection, quality, and preprocessing for the Ames house-price dataset.

Leakage discipline (structural, not by convention):
- `HousePreprocessor` is a single sklearn `BaseEstimator`/`TransformerMixin`
  that learns ALL statistics (medians, one-hot domains, scaler mean/std)
  inside `fit()` — called on the TRAIN split only — and applies them in
  `transform()`. Internally it uses a `ColumnTransformer` with a
  `OneHotEncoder(handle_unknown='ignore')`, so categories unseen at train
  time map to an all-zero row instead of crashing.
- It first adds `has_<col>` 0/1 "absence" flags from the raw NA mask
  (before imputation) so "no garage" / "no pool" stay model-visible.
- NA-means-`MISSING` for categoricals (a learned domain value when missing
  was common in train; for rare NA columns it is just an unused category).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.settings import (ABSENCE_CATS, ABSENCE_NUMS,
                             DROP_CONSTANT_CATS, TARGET)


# ---------------------------------------------------------------------------
# Inspection helpers (pure functions — no state, no leakage)
# ---------------------------------------------------------------------------

def load_raw(path=None) -> pd.DataFrame:
    from config.settings import RAW_HOUSING_PARQUET
    return pd.read_parquet(path or RAW_HOUSING_PARQUET)


def profile_quality(df: pd.DataFrame) -> dict:
    """Row/column health: nulls, duplicates, dtypes, constants."""
    nulls = df.isna().sum()
    return {
        'n_rows': int(len(df)),
        'n_cols': int(df.shape[1]),
        'n_duplicate_rows': int(df.duplicated().sum()),
        'n_null_cells': int(nulls.sum()),
        'nulls_by_col': nulls[nulls > 0].sort_values(ascending=False),
        'constant_numeric_cols': [c for c in df.select_dtypes('number').columns
                                  if df[c].nunique(dropna=True) <= 1],
        'constant_categorical_cols': [c for c in df.select_dtypes('object').columns
                                      if df[c].nunique(dropna=True) <= 1],
    }


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column missing counts, %, and the *meaning* of the NA."""
    rows = []
    for c in df.columns:
        n_missing = int(df[c].isna().sum())
        if n_missing:
            meaning = ('absence' if c in ABSENCE_CATS or c in ABSENCE_NUMS
                       else 'true_unknown')
            rows.append({
                'column': c,
                'n_missing': n_missing,
                'pct_missing': round(100 * n_missing / len(df), 2),
                'na_means': meaning,
                'action': ('has_<col> absence flag + impute'
                            if meaning == 'absence' else 'median / mode impute'),
            })
    if rows:
        return (pd.DataFrame(rows).sort_values('n_missing', ascending=False)
                .reset_index(drop=True))
    return pd.DataFrame(columns=['column', 'n_missing', 'pct_missing',
                                 'na_means', 'action'])


def feature_dictionaries(df: pd.DataFrame) -> dict:
    """Numeric vs categorical column lists, excluding the target."""
    num = [c for c in df.select_dtypes('number').columns if c != TARGET]
    cat = [c for c in df.select_dtypes('object').columns]
    return {
        'numeric': num,
        'categorical': cat,
        'absent_num': [c for c in num if c in ABSENCE_NUMS],
        'absent_cat': [c for c in cat if c in ABSENCE_CATS],
    }


# ---------------------------------------------------------------------------
# Preprocessing transformer (fit on train only)
# ---------------------------------------------------------------------------

def _absence_flags(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """0/1 `has_<col>` flags from the raw NA mask (pre-imputation)."""
    out = pd.DataFrame(index=df.index)
    for c in cols:
        if c in df.columns:
            out[f'has_{c}'] = df[c].notna().astype(int)
    return out


_MISSING = 'MISSING'


class HousePreprocessor(BaseEstimator, TransformerMixin):
    """
    Absence flags + median imputation + one-hot encoding + standard scaling.

    Output feature order:  [has_* flags] + ColumnTransformer features
    (`num:<col>` for scaled numerics, `cat:<col>=<value>` for OHE columns).
    `column_names_` (after fit) names all of them — used for coefficient
    analysis and the report.
    """

    def __init__(self, absent_numeric=None, absent_categorical=None,
                 drop_cats=None, scale=True):
        # sklearn's clone()/get_params() require the constructor args to be
        # stored VERBATIM; normalisation happens in fit() instead.
        self.absent_numeric = absent_numeric
        self.absent_categorical = absent_categorical
        self.drop_cats = drop_cats
        self.scale = scale

    def _normalise_params(self):
        """Normalise the raw constructor args into the lists we actually use."""
        self._absent_numeric_ = list(self.absent_numeric or [])
        self._absent_categorical_ = list(self.absent_categorical or [])
        self._drop_cats_ = list(self.drop_cats or [])

    # -- fit: learns every statistic on the (train) frame passed in --------
    def fit(self, X: pd.DataFrame, y=None) -> 'HousePreprocessor':
        self._normalise_params()
        self._numeric_cols_ = [c for c in X.select_dtypes('number').columns]
        self._categorical_cols_ = [c for c in X.select_dtypes('object').columns
                                   if c not in self._drop_cats_]
        self._flag_cols_ = [f'has_{c}'
                            for c in (self._absent_categorical_ + self._absent_numeric_)
                            if c in X.columns]

        # One ColumnTransformer owns both branches (leak-safe by construction:
        # every sub-estimator is fit on the train frame inside one call).
        # Categorical NAs are filled with the literal 'MISSING' before the
        # encoder, so pandas' NA dtype never reaches sklearn internals.
        num_branch = (SkPipeline([('imputer', SimpleImputer(strategy='median')),
                                  ('scaler', StandardScaler() if self.scale
                                   else 'passthrough')])
                      if self.scale else SimpleImputer(strategy='median'))
        cat_branch = OneHotEncoder(handle_unknown='ignore', drop='if_binary')
        self._ct_ = ColumnTransformer([
            ('num', num_branch, self._numeric_cols_),
            ('cat', cat_branch, self._categorical_cols_),
        ], remainder='drop')

        X_combined = self._combine(X)
        self._ct_.fit(X_combined)

        num_pipe = self._ct_.transformers_[0][1]
        if self.scale:
            self._num_imputer_ = num_pipe.named_steps['imputer']
            self._scaler_ = num_pipe.named_steps['scaler']
        else:
            self._num_imputer_ = num_pipe
            self._scaler_ = None
        self._ohe_ = self._ct_.transformers_[1][1]

        self.column_names_ = list(self._flag_cols_) + list(
            self._ct_.get_feature_names_out())
        return self

    # -- helpers -----------------------------------------------------------
    def _combine(self, X: pd.DataFrame) -> pd.DataFrame:
        """The frame the ColumnTransformer expects: numeric columns (NAs kept,
        imputed inside the pipeline) + categorical columns filled with
        'MISSING' (plain object dtype — pandas 'string' NA breaks sklearn)."""
        X_num = X[self._numeric_cols_].astype(float)
        X_cat = (X[self._categorical_cols_].astype(object)
                 .where(X[self._categorical_cols_].notna(), _MISSING))
        return pd.concat([X_num, X_cat], axis=1)

    # -- transform: apply train-fitted stats to any frame ------------------
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        flags = _absence_flags(X, self._absent_categorical_ + self._absent_numeric_)
        flags = flags.reindex(columns=self._flag_cols_, fill_value=0)
        out = self._ct_.transform(self._combine(X))
        if hasattr(out, 'toarray'):        # sparse OHE block
            out = out.toarray()
        out = np.asarray(out, dtype=float)
        if out.ndim == 1:                 # single-row edge case
            out = out.reshape(1, -1)
        return np.hstack([flags.to_numpy(dtype=float), out])


def drop_identifiers_and_sale(df: pd.DataFrame) -> pd.DataFrame:
    """Drop row identifiers + sale-descriptor columns (known only at deal time)."""
    from config.settings import DROP_COLS
    out = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    return out
