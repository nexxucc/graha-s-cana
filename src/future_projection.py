"""
Future Projection

Generate 30-day forward probability predictions.
"""

import pandas as pd
import numpy as np
from datetime import timedelta


def generate_future_features(last_date, last_tech_values, astro_func, days=30):
    """
    Generate features for future dates (next N days).

    Astronomical features are computed forward deterministically.
    Technical features carry forward the last known values.

    Parameters
    ----------
    last_date : datetime
        Last date in training data
    last_tech_values : dict
        Last known technical feature values {feature: value}
    astro_func : callable
        Function to compute astro features for a date list
    days : int
        Number of days forward

    Returns
    -------
    pd.DataFrame
        Future features (indexed by date)
    """
    # Generate future dates
    future_dates = [last_date + timedelta(days=i) for i in range(1, days + 1)]

    # Compute astro features
    astro_fut = astro_func(future_dates)

    # Carry forward technical features
    fut_df = astro_fut.copy()
    for col, val in last_tech_values.items():
        fut_df[col] = val

    return fut_df


def predict_future_probabilities(fut_df, feat_m3, feat_m4, feat_m5, rf3, rf4, rf5):
    """
    Generate probability predictions for future dates using 3 models.

    Parameters
    ----------
    fut_df : pd.DataFrame
        Future features dataframe
    feat_m3 : list
        M3 feature columns
    feat_m4 : list
        M4 feature columns
    feat_m5 : list
        M5 feature columns
    rf3, rf4, rf5 : RandomForestClassifier
        Trained models

    Returns
    -------
    pd.DataFrame
        Future predictions with Date and probability columns
    """
    fut_df["Prob_Tech"] = rf3.predict_proba(fut_df[feat_m3])[:, 1]
    fut_df["Prob_Astro"] = rf4.predict_proba(fut_df[feat_m4])[:, 1]
    fut_df["Prob_Hybrid"] = rf5.predict_proba(fut_df[feat_m5])[:, 1]

    future_results = pd.DataFrame({
        "Date": fut_df.index,
        "Prob_Tech": fut_df["Prob_Tech"],
        "Prob_Astro": fut_df["Prob_Astro"],
        "Prob_Hybrid": fut_df["Prob_Hybrid"],
    })

    return future_results, fut_df
