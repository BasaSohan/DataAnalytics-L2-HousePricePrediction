"""Shared fixtures: a small deterministic synthetic house dataset + a trained
ridge bundle, so tests never depend on the (larger) raw parquet or a pre-trained
model file."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def _synth_houses(n=300, seed=42) -> pd.DataFrame:
    """
    n synthetic rows mirroring the real dataset's column dtypes.
    price = exp(a + b*log1p(gr_liv_area) + c*log1p(garage_area) + noise),
    right-skewed like saleprice; 25% of garages "absent" (NA).
    """
    rng = np.random.default_rng(seed)
    gr_liv = rng.integers(600, 4000, n).astype(float)
    garage_cars = rng.integers(0, 4, n).astype(float)
    no_garage = rng.random(n) < 0.25
    garage_area = np.where(no_garage, np.nan,
                           garage_cars * rng.uniform(120, 220, n))
    grl = np.log1p(gr_liv)
    ga = np.log1p(np.nan_to_num(garage_area))
    price = np.exp(10.8 + 0.30 * (grl - grl.mean())
                   + 0.12 * (ga - ga.mean())
                   + 0.35 * rng.standard_normal(n))
    price = np.clip(price, 10_000, 900_000).round(0)

    df = pd.DataFrame({
        'order': np.arange(1, n + 1),
        'pid': np.arange(1000, 1000 + n),
        'lot_area': rng.integers(3000, 30000, n).astype(float),
        'lot_frontage': np.where(rng.random(n) < 0.2, np.nan,
                                 rng.integers(20, 100, n).astype(float)),
        'gr_liv_area': gr_liv,
        'total_bsmt_sf': rng.integers(0, 2000, n).astype(float),
        '1st_flr_sf': gr_liv.copy(),
        'overall_qual': rng.integers(3, 9, n).astype(float),
        'overall_cond': rng.integers(2, 8, n).astype(float),
        'year_built': rng.integers(1950, 2008, n),
        'year_remod_add': rng.integers(1950, 2008, n),
        'full_bath': rng.integers(1, 4, n).astype(float),
        'half_bath': rng.integers(0, 2, n).astype(float),
        'bedroom_abvgr': rng.integers(1, 6, n).astype(float),
        'kitchen_abvgr': rng.integers(1, 3, n).astype(float),
        'garage_cars': garage_cars,
        'garage_area': garage_area,
        'garage_yr_blt': np.where(no_garage, np.nan,
                                  rng.integers(1990, 2008, n).astype(float)),
        'pool_area': np.where(rng.random(n) < 0.97, 0.0,
                              rng.uniform(200, 900, n)),
        'misc_val': np.zeros(n),
        'mo_sold': rng.integers(1, 13, n),
        'yr_sold': rng.integers(2006, 2008, n),
        'sale_type': rng.choice(['WD ', 'COD', 'EWC'], n),
        'sale_condition': rng.choice(['Normal', 'Adjeas', 'Abnorm'], n),
        # constant categoricals (dropped by config)
        'street': np.full(n, 'Pave', object),
        'utilities': np.full(n, 'AllPub', object),
        'land_contour': np.full(n, 'Lvl', object),
        'condition_2': np.full(n, 'Norm', object),
        # varying categoricals
        'ms_zoning': rng.choice(['RL', 'RM', 'CAll', 'CR'], n),
        'neighborhood': rng.choice(['NAmes', 'Edwards', 'Gilbert'], n),
        'heating': rng.choice(['GasA', 'Grav', 'WallF'], n),
        'kitchen_qual': rng.choice(['Gd', 'TA', 'Fa', 'Ex'], n),
        'exter_qual': rng.choice(['Gd', 'TA', 'Fa'], n),
        'foundation': rng.choice(['PConc', 'Cment', 'WdDst'], n),
        # NA-means-absent categoricals
        'alley': rng.choice(['Grvl', 'Pave', None], n, p=[0.10, 0.05, 0.85]),
        'fence': rng.choice(['MnPrv', 'Pvcde', None], n, p=[0.15, 0.10, 0.75]),
        'mas_vnr_type': rng.choice(['BrkFace', 'None', 'BrkCmn'], n,
                                   p=[0.20, 0.70, 0.10]),
        'garage_type': np.where(no_garage, None,
                                rng.choice(['Attchd', 'Detchd', 'Basment'], n)),
        'garage_finish': np.where(no_garage, None,
                                  rng.choice(['Fin', 'RFn', 'Unf'], n)),
        'garage_qual': np.where(no_garage, None,
                                rng.choice(['Gd', 'TA', 'Fa'], n)),
        'garage_cond': np.where(no_garage, None,
                                rng.choice(['Gd', 'TA', 'Fa'], n)),
        'pool_qc': np.where(df_price_gt := rng.random(n) < 0.03,
                            rng.choice(['Gd', 'TA'], n), None),
        'misc_feature': rng.choice(['Shed', 'Gar2', None], n,
                                   p=[0.1, 0.1, 0.8]),
        'saleprice': price,
    })
    for c in df.select_dtypes('object').columns:
        df[c] = df[c].astype(object)
    return df


@pytest.fixture(scope='session')
def synth() -> pd.DataFrame:
    return _synth_houses()


@pytest.fixture(scope='session')
def trained_bundle(synth, tmp_path_factory) -> dict:
    """Train a ridge bundle on the synthetic data; return pieces + path."""
    from data_preprocessing import (feature_dictionaries,
                                    drop_identifiers_and_sale)
    from feature_engineering import make_engineered_features, log_target
    from model_training import make_preprocessor, train_model, save_bundle

    df = synth
    d = feature_dictionaries(df)
    dfx = make_engineered_features(drop_identifiers_and_sale(df))
    y = log_target(df['saleprice']).to_numpy()
    preproc = make_preprocessor(absent_numeric=d['absent_num'],
                                absent_categorical=d['absent_cat'])
    m, pre = train_model(dfx, y, 'ridge', preproc, tune=False)
    out_dir = tmp_path_factory.mktemp('bundle')
    p = out_dir / 'bundle.joblib'
    save_bundle(m, pre, path=p, meta={'model': 'ridge', 'synthetic': True})
    return {'bundle_path': str(p), 'preproc': pre, 'model': m}
