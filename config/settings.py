"""
Central configuration for the house-price prediction project.

All paths resolve from PROJECT_ROOT so notebooks, tests, scripts, and the
Streamlit app work regardless of the caller's working directory.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

RAW_HOUSING_PARQUET = RAW_DATA_DIR / 'ames_housing_train.parquet'
PROCESSED_CSV = PROCESSED_DATA_DIR / 'houses_processed.csv'
MODEL_COMPARISON_PATH = PROCESSED_DATA_DIR / 'model_comparison.csv'

# ---------------------------------------------------------------------------
# Dataset metadata (documented source & target)
# ---------------------------------------------------------------------------
DATASET = {
    'name': 'Ames, Iowa – House Sales (Kaggle)',
    'source': ('https://www.kaggle.com/datasets/deborahfjames/ames-iowa-house-sales '
               '— a re-scaled subset of the "Ames Housing" dataset '
               '(M. S. Miller, via the UCI/Ames dataset documentation)'),
    'license': 'Kaggle dataset terms (educational/competitive use); original data '
               'collected from the Ames, Iowa 2006–2007 tax records',
    'target': 'saleprice — final sale price in US dollars (USD)',
    'n_rows': 2930,
    'n_cols': 82,
    'reference_year': 2007,   # sales occurred 2006-2007; used for age features
}

TARGET = 'saleprice'

# Columns that identify a row or describe the SALE (not the property) — dropped
# before feature engineering; they cannot be known when forecasting a property's
# value, and sale_type/sale_condition would encode distressed-deal pricing.
# The target itself is dropped here so it can never leak into the feature frame.
DROP_COLS = ['order', 'pid', 'mo_sold', 'yr_sold',
             'sale_type', 'sale_condition', 'saleprice']

# Categorical columns whose NA means "the property has no such feature"
# (93% have no garage, 99% have no pool, ...). Before mode-imputation we add a
# `has_<col>` 0/1 indicator so "absent" is a model-visible state instead of a
# silent default like "unfenced/unattached".
ABSENCE_CATS = [
    'alley', 'mas_vnr_type', 'garage_type', 'garage_finish', 'garage_qual',
    'garage_cond', 'pool_qc', 'fence', 'misc_feature', 'bsmt_qual',
    'bsmt_cond', 'bsmt_exposure', 'bsmtfin_type_1', 'bsmtfin_type_2',
    'fireplace_qu',
]

# Numeric columns whose NA means "feature absent / zero area".
ABSENCE_NUMS = [
    'mas_vnr_area', 'garage_area', 'garage_yr_blt', 'bsmtfin_sf_1',
    'bsmtfin_sf_2', 'bsmt_unf_sf', 'total_bsmt_sf', 'bsmt_full_bath',
    'bsmt_half_bath', 'garage_cars', 'pool_area', 'misc_val',
]

# Constant or near-constant categoricals dropped outright (zero predictive
# variance): verified in the inspection stage of the notebook.
DROP_CONSTANT_CATS = ['street', 'utilities', 'land_contour', 'condition_2']

# ---------------------------------------------------------------------------
# Modelling
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.2          # 80/20 baseline split
CV_FOLDS = 5
LOG_TARGET = True        # saleprice is right-skewed; log1p target is the working target

MODEL_ALPHA_GRID = {'ridge': [0.1, 1.0, 10.0, 100.0, 1000.0],
                    'lasso': [0.001, 0.01, 0.1, 1.0, 10.0]}

MODELS_DIR = PROJECT_ROOT / 'models'
MODELS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_BUNDLE_PATH = MODELS_DIR / 'house_price_model.joblib'

# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
OUTPUTS_DIR = PROJECT_ROOT / 'outputs'
FIGURES_DIR = OUTPUTS_DIR / 'figures'
REPORTS_DIR = OUTPUTS_DIR / 'reports'
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
HTML_REPORT_PATH = REPORTS_DIR / 'house_price_analysis.html'
