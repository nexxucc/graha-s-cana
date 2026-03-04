"""
Model Training

Train baseline and machine learning models.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from .config import RF_PARAMS, FEAT_M3, FEAT_M4, FEAT_M5


def train_models(train_df, test_df):
    """
    Train all 5 models on train set and generate predictions on test set.

    Returns dictionary with model results.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training set
    test_df : pd.DataFrame
        Test set

    Returns
    -------
    dict
        Model results dictionary with keys: M1, M2, M3, M4, M5
        Each model contains: name, prob, pred, color, ls, rf (if applicable), feats
    """

    y_train = train_df["Target"]
    y_test = test_df["Target"]

    # --- M1: Buy and Hold ---
    # Always predicts bullish (probability = 1.0)
    m1_prob = np.ones(len(test_df))
    m1_pred = np.ones(len(test_df), dtype=int)

    # --- M2: Moving Average Crossover ---
    # Signal when MA50 > MA200
    m2_prob = (test_df["MA50"] > test_df["MA200"]).astype(float).values
    m2_pred = (m2_prob > 0.5).astype(int)

    # --- M3: Technical Model (MACD + RSI) ---
    rf3 = RandomForestClassifier(**RF_PARAMS)
    rf3.fit(train_df[FEAT_M3], y_train)
    m3_prob = rf3.predict_proba(test_df[FEAT_M3])[:, 1]
    m3_pred = rf3.predict(test_df[FEAT_M3])

    # --- M4: Astro-Only Model ---
    rf4 = RandomForestClassifier(**RF_PARAMS)
    rf4.fit(train_df[FEAT_M4], y_train)
    m4_prob = rf4.predict_proba(test_df[FEAT_M4])[:, 1]
    m4_pred = rf4.predict(test_df[FEAT_M4])

    # --- M5: Hybrid Model (Tech + Astro) ---
    rf5 = RandomForestClassifier(**RF_PARAMS)
    rf5.fit(train_df[FEAT_M5], y_train)
    m5_prob = rf5.predict_proba(test_df[FEAT_M5])[:, 1]
    m5_pred = rf5.predict(test_df[FEAT_M5])

    # Package results
    models = {
        "M1": {
            "name": "Buy & Hold",
            "prob": m1_prob,
            "pred": m1_pred,
            "color": "#888888",
            "ls": "-",
        },
        "M2": {
            "name": "MA Crossover",
            "prob": m2_prob,
            "pred": m2_pred,
            "color": "#2ca02c",
            "ls": "--",
        },
        "M3": {
            "name": "Technical (RF)",
            "prob": m3_prob,
            "pred": m3_pred,
            "color": "#1f77b4",
            "ls": "-",
            "rf": rf3,
            "feats": FEAT_M3,
        },
        "M4": {
            "name": "Astro-Only (RF)",
            "prob": m4_prob,
            "pred": m4_pred,
            "color": "#d62728",
            "ls": "-.",
            "rf": rf4,
            "feats": FEAT_M4,
        },
        "M5": {
            "name": "Hybrid (RF)",
            "prob": m5_prob,
            "pred": m5_pred,
            "color": "#9467bd",
            "ls": "-",
            "rf": rf5,
            "feats": FEAT_M5,
        },
    }

    print("✅  All 5 models trained")

    return models
