"""
Configuration for Graha-Sūcana v2.0

All constants, feature lists, and model hyperparameters.
"""

# Random seed for reproducibility
SEED = 42

# Data Configuration
TICKERS = ["^NSEI", "^NSEBANK", "^BSESN"]
START_DATE = "1996-01-01"
TARGET_TICKER = "^NSEI"

# Feature Engineering Horizon
H = 5  # forward-return horizon in days

# Backtesting Configuration
THRESHOLD = 0.65  # probability threshold for signal generation
TRAIN_FRAC = 0.70  # 70/30 train/test split

# Random Forest Hyperparameters
RF_PARAMS = {
    'n_estimators': 350,
    'max_depth': 8,
    'random_state': SEED,
    'n_jobs': -1
}

# Feature Groups
FEAT_TECH = ["MACD", "MACD_hist", "RSI"]

FEAT_ASTRO = ["moon_sin", "moon_cos", "sep_sin", "sep_cos",
              "nak_sin", "nak_cos"]

# Model Feature Sets
FEAT_M3 = FEAT_TECH  # Technical only

FEAT_M4 = FEAT_ASTRO  # Astro-only

FEAT_M5 = FEAT_TECH + FEAT_ASTRO  # Hybrid (Tech + Astro)

# Crisis Periods for Analysis
CRISIS_PERIODS = {
    "1996–2007 (Normal)":       ("1996-01-01", "2007-12-31"),
    "2008–2009 (GFC)":          ("2008-01-01", "2009-12-31"),
    "2020 (COVID Crash)":       ("2020-01-01", "2020-12-31"),
    "2021–Present (Post-COVID)": ("2021-01-01", "2099-12-31"),
}

# Statistical Testing
BOOTSTRAP_SAMPLES = 1000
PERMUTATION_SAMPLES = 100

# Rolling Window (days) for performance analysis
ROLLING_WINDOW = 252

# Paths
EPHEMERIS_FILE = "de421.bsp"
FIGURES_DIR = "outputs/figures"
TABLES_DIR = "outputs/tables"
