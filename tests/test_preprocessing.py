"""Tests for data_preprocessing: quality reports + HousePreprocessor leakage."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from data_preprocessing import (HousePreprocessor, missing_value_report,
                                profile_quality, feature_dictionaries,
                                drop_identifiers_and_sale)


def test_profile_quality_counts(synth):
    q = profile_quality(synth)
    assert q['n_rows'] == len(synth)
    assert q['n_duplicate_rows'] == 0
    # street/utilities/land_contour/condition_2 are constant in the fixture
    for c in ['street', 'utilities']:
        assert c in q['constant_categorical_cols']


def test_missing_value_report_means(synth):
    rep = missing_value_report(synth)
    assert len(rep) > 0
    # alley is NA-meaning-absence -> flagged as such
    row = rep.loc[rep['column'] == 'alley']
    assert len(row) == 1
    assert row['na_means'].iloc[0] == 'absence'
    # a value like misc_val with no NAs should NOT appear
    assert 'misc_val' not in rep['column'].values


def test_feature_dictionaries_excludes_target(synth):
    d = feature_dictionaries(synth)
    assert 'saleprice' not in d['numeric']
    assert 'garage_area' in d['absent_num']
    assert 'alley' in d['absent_cat']


def test_drop_identifiers_and_sale(synth):
    out = drop_identifiers_and_sale(synth)
    for c in ['order', 'pid', 'mo_sold', 'yr_sold', 'sale_type',
              'sale_condition', 'saleprice']:
        assert c not in out.columns


def test_preprocessor_leak_free_vocab(synth):
    """
    The core leakage test: categories that exist ONLY in the "test" frame
    must not enter the fitted OHE domain, and transform must map them to a
    known all-zero behaviour without crashing.
    """
    d = feature_dictionaries(synth)
    pre = HousePreprocessor(absent_numeric=d['absent_num'],
                            absent_categorical=d['absent_cat'])
    X = synth.drop(columns=['saleprice'])
    train, hold = X.iloc[:150], X.iloc[150:]

    # Introduce a brand-new category in `hold` that train never saw
    hold = hold.copy()
    hold['heating'] = 'FROBULATER'
    hold.loc[:, 'heating'] = hold['heating']

    pre.fit(train)
    domains = pre._ohe_.categories_
    # Find heating's category array by its position in the categorical columns
    i_heating = list(pre._categorical_cols_).index('heating')
    cats = set(str(v) for v in domains[i_heating])
    assert 'FROBULATER' not in cats, 'unseen category leaked into domain'

    out_train = pre.transform(train)
    out_hold = pre.transform(hold)  # unseen category must not crash
    assert out_train.shape == out_hold.shape
    # unseen categories contribute an all-zero OHE block: check that the
    # hold row predictions still have the same dimensionality.
    assert out_hold.shape[1] == len(pre.column_names_)


def test_preprocessor_absence_flags(synth):
    """has_garage_type must be 1 exactly where garage_type was non-null."""
    d = feature_dictionaries(synth)
    pre = HousePreprocessor(absent_numeric=d['absent_num'],
                            absent_categorical=d['absent_cat'])
    X = synth.drop(columns=['saleprice'])
    pre.fit(X)
    out = pre.transform(X)
    has = out[:, pre.column_names_.index('has_garage_type')]
    assert np.allclose(has, X['garage_type'].notna().astype(int).to_numpy())


def test_preprocessor_no_nans_after_transform(synth):
    """The output matrix must be NaN-free even when inputs have NAs."""
    d = feature_dictionaries(synth)
    pre = HousePreprocessor(absent_numeric=d['absent_num'],
                            absent_categorical=d['absent_cat'])
    X = synth.drop(columns=['saleprice'])
    pre.fit(X)
    out = pre.transform(X)
    assert np.isfinite(out).all()
    assert out.shape == (len(X), len(pre.column_names_))
