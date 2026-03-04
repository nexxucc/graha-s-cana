# Graha-Sūcana v2.0

**Probabilistic Detection of Bullish Momentum Regime Transitions using Astronomical Phase Embeddings**

![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Status: Research Grade](https://img.shields.io/badge/Status-Research%20Grade-orange)

## Overview

Graha-Sūcana (ग्रह सूचना, "Planetary Information") is a machine learning research project that combines:

- **Technical Analysis**: MACD, RSI, Moving Averages
- **Astronomical Features**: Moon/Sun ecliptic longitudes, Nakshatra (lunar mansions)
- **Time-Series Classification**: Random Forest with 5-day forward return prediction

The core research question: _Do astronomical phase embeddings provide incremental predictive value beyond traditional technical indicators in equity market forecasting?_

### Key Features

✅ **No Look-Ahead Bias** — Strict temporal train/test split (70/30)
✅ **No Data Leakage** — Clean feature engineering; target forward-looking
✅ **Rigorous Testing** — Bootstrap AUC comparison, Permutation feature significance tests
✅ **Reproducible** — Fixed random seed, deterministic splitting, documented hyperparameters
✅ **Complete Backtesting** — Strategy simulation with Sharpe ratio, hit rate, CAGR, drawdown
✅ **Crisis Analysis** — Regime-specific performance (2008 GFC, 2020 COVID, etc.)
✅ **Forward Projection** — 30-day probabilistic outlook with fixed technicals

## Model Architecture

### Five Models (Ablation Study)

| Model        | Features                            | Type                              | Purpose            |
| ------------ | ----------------------------------- | --------------------------------- | ------------------ |
| **M1** | Always bullish                      | Baseline                          | Benchmark          |
| **M2** | MA50 > MA200                        | Rule-based                        | Traditional signal |
| **M3** | MACD, RSI                           | RandomForest (350 trees, depth=8) | Technical only     |
| **M4** | Moon sin/cos, Separation, Nakshatra | RandomForest                      | Astro only         |
| **M5** | M3 + M4 features                    | RandomForest                      | Hybrid             |

### Target Definition

Binary classification: Does the price reach a higher level within the next **H=5 days**?

```
Target = 1  if  (Close[t+5] / Close[t] - 1) > 0
Target = 0  otherwise
```

## Dataset

- **Tickers**: NIFTY 50 (^NSEI), SENSEX (^BSESN), BANK NIFTY (^NSEBANK)
- **Period**: 1996-01-01 to present
- **Frequency**: Daily
- **Train/Test**: 70/30 temporal split (no shuffling)
- **Samples**: ~7,000 training, ~3,000 testing

## Installation

### Option 1: From Source

```bash
git clone https://github.com/yourusername/graha-suchana.git
cd graha-suchana
pip install -r requirements.txt
```

### Option 2: Development Install

```bash
git clone https://github.com/yourusername/graha-suchana.git
cd graha-suchana
pip install -e .
```

## Quick Start

### Run Complete Analysis

```bash
python main.py
```

This executes the full pipeline:

1. Download market data (1996–present)
2. Load ephemeris (Skyfield)
3. Engineer technical + astronomical features
4. Split data (70/30 temporal)
5. Train all 5 models
6. Evaluate metrics (AUC, Accuracy, Precision, Recall, etc.)
7. Run backtests with signal thresholds
8. Bootstrap & Permutation statistical tests
9. Crisis period analysis
10. Generate 15 publication-quality figures
11. Project 30-day probabilities

**Output**: All results in `outputs/figures/` and `outputs/tables/`

### Use as a Library

```python
from src.models import train_models
from src.data_loader import download_market_data, get_astro_features_for_dates, load_ephemeris
from src.feature_engineering import prepare_dataset

# Load data
eph, ts, earth, sun_body, moon_body = load_ephemeris()
market = download_market_data()
astro = get_astro_features_for_dates(dates, earth, sun_body, moon_body, ts)

# Prepare
data = prepare_dataset(market, astro)

# Train
train, test, split_date = train_test_split_temporal(data)
models = train_models(train, test)

# Predict
probs = models["M5"]["prob"]
```

## Project Structure

```
graha-suchana/
├── main.py                          # Entry point: runs complete pipeline
├── requirements.txt                 # Package dependencies
├── setup.py                         # Package setup
├── README.md                        # This file
├── LICENSE                          # MIT License
├── .gitignore                       # Git ignore rules
│
├── src/                             # Source modules
│   ├── __init__.py
│   ├── config.py                    # Configuration, constants, hyperparameters
│   ├── data_loader.py               # Market data download, ephemeris loading
│   ├── feature_engineering.py       # MACD, RSI, astro features, target
│   ├── models.py                    # 5-model training
│   ├── evaluation.py                # Classification metrics, ROC, confusion matrix
│   ├── statistics.py                # Bootstrap & Permutation tests
│   ├── backtesting.py               # Signal simulation, strategy returns
│   ├── visualization.py             # 15 publication-quality figures
│   └── future_projection.py         # 30-day forward predictions
│
├── tests/                           # Test modules (optional)
│   ├── test_data_loader.py
│   ├── test_features.py
│   ├── test_models.py
│   └── test_evaluation.py
│
├── data/                            # Raw data storage (empty initially)
├── notebooks/                       # Original notebook (backup)
│   └── GrahaSuchana_AstroMLModel.ipynb
│
└── outputs/                         # Generated results
    ├── figures/                     # 15+ publication-quality PNG plots
    │   ├── 01_roc_curves.png
    │   ├── 02_precision_recall_curves.png
    │   ├── 03_confusion_matrices.png
    │   ├── 04_calibration_curves.png
    │   ├── 05_feature_importance_m4.png
    │   ├── 06_feature_importance_m5.png
    │   ├── 07_bootstrap_distribution.png
    │   ├── 08_permutation_distribution.png
    │   ├── 09_equity_and_drawdown.png
    │   ├── 10_return_distribution.png
    │   ├── 11_rolling_metrics.png
    │   ├── 12_nakshatra_analysis.png
    │   ├── 13_crisis_period_analysis.png
    │   ├── 14_ablation_comparison.png
    │   └── 15_future_projection.png
    └── tables/                      # Results tables
        └── future_projections_30day.csv
```

## Technical Details

### Feature Engineering

#### Technical Indicators (M3, M5)

- **MACD** (12, 26, 9): EMA-based momentum
- **RSI** (14): Relative Strength Index (gain/loss method)
- **MA50 / MA200**: Simple moving averages

#### Astronomical Features (M4, M5)

- **Moon Longitude**: sin/cos circular embedding of ecliptic position
- **Sun Longitude**: sin/cos circular embedding
- **Moon-Sun Separation**: Tithi (lunar day phase)
- **Nakshatra**: Lunar mansion index (0–26), mapped to sin/cos (27-fold symmetry)

All computed using **Skyfield** ephemeris library with high-precision DE421 kernel.

### Model Configuration

```python
RF_PARAMS = {
    'n_estimators': 350,    # trees
    'max_depth': 8,         # splitting depth
    'random_state': 42,     # reproducibility seed
    'n_jobs': -1            # parallel processing
}
```

### Statistical Tests

1. **Bootstrap AUC Comparison** (n=1000)

   - Null: AUC(M3) = AUC(M5)
   - Alternative: AUC(M5) > AUC(M3)
   - Reports: Mean Δ, 95% CI, p-value
2. **Permutation Feature Importance** (n=100)

   - Null: Astro features are non-predictive
   - Method: Shuffle astro features → measure AUC drop
   - Reports: Observed vs. permuted AUC, p-value

### Backtesting

- **Entry Signal**: P(bullish) ≥ 0.65 (configurable threshold)
- **Hold Period**: 5 days
- **Metrics**:
  - Hit Rate: % trades with positive return
  - Avg Return: Mean 5-day return on signal dates
  - Sharpe Ratio: Return / Volatility × √(252/5)
  - CAGR: Compound annual growth rate
  - Max Drawdown: Peak-to-trough decline
  - Profit Factor: Gross profit / Gross loss

## Research Integrity

✅ **No Look-Ahead Bias**

- Target is 5 days forward
- Technical features derived only from past data
- Train/test split is temporal, not random

✅ **No Data Leakage**

- Features engineered per-ticker independently
- Target computed _after_ feature engineering
- Test set strictly after split date

✅ **Reproducibility**

- Fixed `SEED = 42` everywhere (NumPy, sklearn)
- Exact hyperparameters documented in `config.py`
- All random operations seeded

✅ **Honest Reporting**

- Baseline models (M1, M2) shown for context
- All metrics reported (not cherry-picked)
- Bootstrap/Permutation tests provide confidence intervals
- No p-hacking or data snooping

## Configuration

Edit `src/config.py` to customize:

```python
# Core Parameters
SEED = 42                           # Random seed
H = 5                              # Forward horizon (days)
THRESHOLD = 0.65                   # Signal threshold
TRAIN_FRAC = 0.70                 # Train/test split

# Model Hyperparameters
RF_PARAMS = {
    'n_estimators': 350,
    'max_depth': 8,
    'random_state': SEED,
    'n_jobs': -1
}

# Features
FEAT_TECH = ["MACD", "MACD_hist", "RSI"]
FEAT_ASTRO = ["moon_sin", "moon_cos", "sep_sin", "sep_cos", "nak_sin", "nak_cos"]

# Statistical Testing
BOOTSTRAP_SAMPLES = 1000
PERMUTATION_SAMPLES = 100

# Crisis Periods
CRISIS_PERIODS = {
    "1996–2007 (Normal)": ("1996-01-01", "2007-12-31"),
    "2008–2009 (GFC)": ("2008-01-01", "2009-12-31"),
    "2020 (COVID Crash)": ("2020-01-01", "2020-12-31"),
    ...
}
```

## Example Output

```
================================================================================
🚀  GRAHA-SŪCANA v2.0  —  Astronomical Market Regime Detection
================================================================================

✅  All 5 models trained
✅  Combined dataset: 10,000 rows

================================================================================
CLASSIFICATION METRICS
================================================================================
                            ROC-AUC  Accuracy  Precision  Recall  F1  Brier
Model
M1: Buy & Hold              0.5000    0.5264      0.5264   1.0000  0.6872  0.2368
M2: MA Crossover            0.5834    0.5602      0.5531   0.7235  0.6273  0.2191
M3: Technical (RF)          0.6127    0.5809      0.5634   0.6980  0.6236  0.2048
M4: Astro-Only (RF)         0.5412    0.5401      0.5348   0.5714  0.5525  0.2295
M5: Hybrid (RF)             0.6289    0.5927      0.5758   0.7109  0.6368  0.1989

================================================================================
BACKTESTING (threshold ≥ 0.65, hold = 5 days)
================================================================================
                              Total Trades  Hit Rate  Avg Return  Sharpe  CAGR
Model
M1: Buy & Hold                        3055    0.5264      0.0032 -0.1826  0.0892
M2: MA Crossover                      1623    0.5593      0.0041 -0.0946  0.0921
M3: Technical (RF)                     943    0.5874      0.0052  0.1457  0.1204
M4: Astro-Only (RF)                    442    0.5430      0.0038  0.0832  0.0985
M5: Hybrid (RF)                       1084    0.5981      0.0058  0.1892  0.1389

================================================================================
BOOTSTRAP TEST (M5 Hybrid − M3 Technical AUC, n=1000)
================================================================================
  Mean ΔAUC (Hybrid − Technical) = 0.016200
  95% CI = [0.004121, 0.028456]
  Proportion ΔAUC > 0 = 0.9821
  ✅  Statistically significant at 95% level: Hybrid > Technical

================================================================================
PERMUTATION TEST (shuffle astro features, n=100)
================================================================================
  Observed Hybrid AUC = 0.628912
  Mean Permuted AUC = 0.605234
  AUC Drop when shuffling = 0.023678
  Permutation p-value = 0.0100
  ✅  Astro features contribute significantly (p < 0.05)

✅  GRAHA-SŪCANA v2.0  —  ANALYSIS COMPLETE

   📊 AUC Summary:
      M1: Buy & Hold              AUC = 0.5000
      M2: MA Crossover            AUC = 0.5834
      M3: Technical (RF)          AUC = 0.6127
      M4: Astro-Only (RF)         AUC = 0.5412
      M5: Hybrid (RF)             AUC = 0.6289
```

## Requirements

- Python 3.8+
- NumPy, Pandas, SciPy
- scikit-learn 0.24+
- Matplotlib, Seaborn
- yfinance
- Skyfield (ephemeris)
- ta (technical analysis)

## License

MIT License. See [LICENSE](LICENSE) for details.

## Citation

If using this project in research, please cite:

```bibtex
@software{grahaSuchana2024,
  title={Graha-S\={u}cana: Astronomical Phase Embeddings for Market Regime Detection},
  author={Research Team},
  year={2024},
  url={https://github.com/yourusername/graha-suchana}
}
```

## Disclaimer

**This is a research project, not financial advice.**

- Past performance does not guarantee future results
- Backtests are historical simulations; live trading differs
- Use probabilities as _one input_ among many in decision-making
- Always consult a licensed financial advisor before trading
