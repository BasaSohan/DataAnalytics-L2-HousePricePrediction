"""
Interactive property price prediction (Streamlit).

Run with:
    .venv/bin/streamlit run app.py

Uses the EXACT preprocessing pipeline saved at training time (via
src/predict.py -> PricePredictor), validates user input, and shows a
prediction with an optional 5-95% interval when quantile models are present.
"""
import sys
from pathlib import Path

# Make src/ + config importable when launched as `streamlit run app.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import streamlit as st

from config.settings import MODEL_BUNDLE_PATH
from predict import PricePredictor, PredictionInputError

st.set_page_config(page_title='House Price Prediction', layout='wide')
st.title('Ames House Price Prediction')
st.caption('Predicts a property’s sale price from its characteristics. '
           'Predictions use the saved training pipeline (imputation, one-hot '
           'encoding, scaling) with zero drift, and are **estimates** — '
           'not appraisals.')

MODEL_PATH = MODEL_BUNDLE_PATH
if not MODEL_PATH.exists():
    st.error('Model not found at ' + str(MODEL_PATH) +
             '. Run the notebook first to train & save the pipeline.')
    st.stop()

predictor = PricePredictor()
meta = predictor.meta

st.sidebar.header('Model')
st.sidebar.write(f"Best estimator: **{meta.get('model', 'n/a')}**")
if 'test_r2' in meta:
    st.sidebar.write(f"Test R²: **{meta['test_r2']:.4f}**")
if 'test_mae' in meta:
    st.sidebar.write(f"Test MAE: **${meta['test_mae']:,.0f}**")

st.sidebar.divider()
st.sidebar.subheader('Input')

# --- minimal, validated input form ----------------------------------------
NEIGHBORHOODS = ['NAmes', 'CollgCr', 'OldTown', 'Edwards', 'Somerst',
                 'Gilbert', 'NridgHt', 'Sawyer', 'NWAmes', 'SawyerW',
                 'BrkSide', 'Crawfor', 'Mitchel', 'NoRidge', 'Timber',
                 'ClearCr', 'StoneBr', 'SWISU', 'Blmngtn', 'BrDale',
                 'MeadowV', 'Veenker', 'NPkVill', 'Blueste', 'Greens',
                 'GrnHill', 'Landmrk']
HEATING = ['GasA', 'GasW', 'Grav', 'Wall', 'OthW', 'Floor']
KITCHEN = ['Ex', 'Gd', 'TA', 'Fa', 'Po']

with st.sidebar.form('predict_form'):
    lot_area = st.number_input('Lot area (sq ft)', min_value=500,
                               max_value=500_000, value=8_450, step=50)
    gr_liv_area = st.number_input('Above-grade living area (sq ft)',
                                  min_value=200, max_value=15_000,
                                  value=1_710, step=10)
    total_bsmt_sf = st.number_input('Basement area (sq ft)', min_value=0,
                                    max_value=10_000, value=500, step=10)
    overall_qual = st.slider('Overall quality (1–10)', 1, 10, 7)
    year_built = st.number_input('Year built', min_value=1770, max_value=2020,
                                 value=2002)
    neighborhood = st.selectbox('Neighborhood', NEIGHBORHOODS, index=0)
    heating = st.selectbox('Heating', HEATING, index=0)
    kitchen_qual = st.selectbox('Kitchen quality', KITCHEN, index=1)

    submitted = st.form_submit_button('Predict price')

if submitted:
    user_input = {
        'lot_area': lot_area, 'gr_liv_area': gr_liv_area,
        'total_bsmt_sf': total_bsmt_sf, 'overall_qual': overall_qual,
        'year_built': year_built, 'neighborhood': neighborhood,
        'heating': heating, 'kitchen_qual': kitchen_qual,
    }
    try:
        result = predictor.predict(user_input, with_interval=True)
        price = result['price_usd']
        iv = result['interval_usd']

        col1, col2 = st.columns([2, 1])
        with col1:
            st.metric('Estimated sale price', f'${price:,.0f}')
            if iv:
                st.caption(f'5–95% interval: ${iv["p05"]:,.0f} – '
                           f'${iv["p95"]:,.0f}')
        with col2:
            if iv:
                width = max(0.05, min(0.9, (iv['p95'] - iv['p05']) / max(price, 1)))
                st.progress(min(1.0, width), text='interval width / price')
        st.success('Prediction generated with the exact training-time '
                   'preprocessing pipeline.')
    except PredictionInputError as e:
        st.error('**Input validation failed** — fix these fields:')
        for field, reason in e.fields.items():
            st.write(f'- `{field}`: {reason}')
else:
    st.info('Fill the sidebar form and press **Predict price**.')
