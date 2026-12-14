"""Tests for predict: input validation + trained-model parity."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from predict import PricePredictor, PredictionInputError, validate_input


@pytest.fixture(scope='module')
def predictor(trained_bundle) -> PricePredictor:
    return PricePredictor(model_path=trained_bundle['bundle_path'])


# ---------------------------------------------------------------------------
# validate_input (explicitly required by the task)
# ---------------------------------------------------------------------------

VALID_INPUT = {
    'lot_area': 8450,
    'gr_liv_area': 1710,
    'total_bsmt_sf': 500,
    'overall_qual': 7,
    'year_built': 2002,
    'neighborhood': 'NAmes',
    'heating': 'GasA',
    'kitchen_qual': 'Gd',
}


def test_validate_accepts_complete_valid_input():
    v = validate_input(dict(VALID_INPUT))
    assert v['lot_area'] == 8450.0
    assert v['neighborhood'] == 'NAmes'


def test_validate_rejects_non_dict():
    with pytest.raises(PredictionInputError) as e:
        validate_input(['not', 'a', 'dict'])
    assert e.value.fields['input'] == 'not a dict'


def test_validate_rejects_none():
    with pytest.raises(PredictionInputError) as e:
        validate_input(None)
    assert e.value.fields['input'] == 'not a dict'


def test_validate_rejects_missing_required():
    with pytest.raises(PredictionInputError) as e:
        validate_input({})
    for f in ['lot_area', 'gr_liv_area', 'total_bsmt_sf', 'overall_qual',
              'year_built', 'neighborhood', 'heating', 'kitchen_qual']:
        assert f in e.value.fields


def test_validate_rejects_non_numeric():
    with pytest.raises(PredictionInputError) as e:
        validate_input({'lot_area': 'abc'})
    assert 'not a number' in e.value.fields['lot_area']


def test_validate_rejects_out_of_range():
    with pytest.raises(PredictionInputError) as e:
        validate_input({'lot_area': -5})
    assert 'out of plausible range' in e.value.fields['lot_area']


def test_validate_rejects_non_finite():
    with pytest.raises(PredictionInputError) as e:
        validate_input({'lot_area': float('nan')})
    assert 'not a finite number' in e.value.fields['lot_area']


def test_validate_rejects_unseen_category(trained_bundle):
    p = PricePredictor(model_path=trained_bundle['bundle_path'])
    bad = dict(VALID_INPUT)
    bad['neighborhood'] = 'NOT_A_HOOD'
    with pytest.raises(PredictionInputError) as e:
        p.predict(bad, with_interval=False)
    assert 'unseen value' in e.value.fields['neighborhood']


def test_validate_rejects_empty_categorical():
    with pytest.raises(PredictionInputError) as e:
        validate_input({'neighborhood': '  '})
    assert 'empty / NA' in e.value.fields['neighborhood']


# ---------------------------------------------------------------------------
# PricePredictor
# ---------------------------------------------------------------------------

def test_predictor_predict_valid_input(predictor):
    r = predictor.predict(dict(VALID_INPUT), with_interval=False)
    assert r['validated'] is True
    assert 10_000 < r['price_usd'] < 2_000_000


def test_predictor_train_serve_parity(predictor):
    """predict() must equal calling the saved pipeline directly on the
    validated row (train/serve parity requirement)."""
    r = predictor.predict(dict(VALID_INPUT), with_interval=False)
    cleaned = validate_input(dict(VALID_INPUT), predictor._cat_domains)
    row = predictor._row_frame(cleaned)
    direct = float(np.expm1(predictor.pipeline.predict(row)[0]))
    assert r['price_usd'] == pytest.approx(direct, rel=1e-9)


def test_predictor_batch_flags_invalid_rows(predictor):
    rows = [dict(VALID_INPUT), {}, predictor.example_inputs()[0]]
    out = predictor.predict_batch(rows)
    assert out.loc[0, 'error'] == ''
    assert np.isnan(out.loc[1, 'price_usd'])
    assert 'missing required feature' in out.loc[1, 'error']
    assert out.loc[2, 'error'] == ''
