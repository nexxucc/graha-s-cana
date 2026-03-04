"""
Backtesting Engine

Simulate trading signals and compute performance metrics.
"""

import pandas as pd
import numpy as np
from .config import H, THRESHOLD


def run_backtest(test_df, models):
    """
    Run backtest for all models on test set.

    Generates signals based on probability threshold and calculates:
    - Hit rate (% positive returns)
    - Average return
    - Sharpe ratio
    - Maximum drawdown
    - CAGR

    Parameters
    ----------
    test_df : pd.DataFrame
        Test set with 'fwd_ret' column
    models : dict
        Models dictionary with probabilities
    threshold : float, optional
        Probability threshold for signals. Defaults to THRESHOLD config.

    Returns
    -------
    pd.DataFrame
        Backtest results table
    """
    test_df = test_df.copy()
    test_df["BnH_ret"] = test_df["fwd_ret"]

    bt_rows = []

    for k, m in models.items():
        p = m["prob"]

        # Generate signals
        if k == "M1":
            sig = m["pred"]  # Always trade
        elif k == "M2":
            sig = m["pred"]  # MA crossover rule
        else:
            sig = (p >= THRESHOLD).astype(int)  # Probability threshold

        test_df[f"sig_{k}"] = sig
        test_df[f"sret_{k}"] = sig * test_df["fwd_ret"]

        # Get returns on signal dates
        cap = test_df.loc[sig == 1, "fwd_ret"]
        n = len(cap)

        if n == 0:
            bt_rows.append({
                "Model": f"{k}: {m['name']}",
                "Total Trades": 0,
                "Hit Rate": np.nan,
                "Avg Return": np.nan,
                "Median Ret": np.nan,
                "Sharpe": np.nan,
                "CAGR": np.nan,
                "Volatility": np.nan,
                "Max DD": np.nan,
                "Profit Fac": np.nan,
            })
            continue

        # Compute metrics
        wins = (cap > 0).sum()
        losses = (cap <= 0).sum()
        gross_profit = cap[cap > 0].sum() if (cap > 0).any() else 0
        gross_loss = abs(cap[cap <= 0].sum()) if (cap <= 0).any() else 1e-9

        avg_r = cap.mean()
        med_r = cap.median()
        std_r = cap.std()
        sharpe = (avg_r / std_r * np.sqrt(252 / H)) if std_r > 0 else 0

        # Cumulative equity and drawdown
        eq = cap.cumsum()
        dd = eq - eq.cummax()
        max_dd = dd.min() if len(dd) > 0 else np.nan

        # CAGR
        n_years = (test_df.index[-1] - test_df.index[0]).days / 365.25
        total_growth = 1 + cap.sum()
        cagr = (total_growth ** (1 / n_years) -
                1) if (n_years > 0 and total_growth > 0) else 0

        profit_fac = gross_profit / gross_loss if gross_loss > 1e-9 else np.inf

        bt_rows.append({
            "Model": f"{k}: {m['name']}",
            "Total Trades": n,
            "Hit Rate": wins / n,
            "Avg Return": avg_r,
            "Median Ret": med_r,
            "Sharpe": sharpe,
            "CAGR": cagr,
            "Volatility": std_r,
            "Max DD": max_dd,
            "Profit Fac": profit_fac,
        })

    bt_df = pd.DataFrame(bt_rows).set_index("Model")

    return test_df, bt_df


def compute_crisis_period_analysis(test_df, models, crisis_periods, H_days):
    """
    Analyze model performance across different market regimes/crisis periods.

    Parameters
    ----------
    test_df : pd.DataFrame
        Test set with signals and returns
    models : dict
        Models dictionary
    crisis_periods : dict
        Dictionary mapping period names to (start_date, end_date) tuples
    H_days : int
        Forward horizon in days

    Returns
    -------
    pd.DataFrame
        Performance metrics by crisis period
    """
    crisis_results = []

    for period_name, (p_start, p_end) in crisis_periods.items():
        mask = (test_df.index >= p_start) & (test_df.index <= p_end)
        sub = test_df.loc[mask]

        if len(sub) < 20:
            continue

        y_sub = sub["Target"]

        for k, m in models.items():
            # Extract subset of probabilities
            p_idx = test_df.loc[mask].index
            p_sub_vals = m["prob"][mask.values] if isinstance(
                m["prob"], np.ndarray) else m["prob"].loc[p_idx].values

            pred_sub = (p_sub_vals > 0.5).astype(int)
            sig_sub = sub[f"sig_{k}"].values if f"sig_{k}" in sub.columns else pred_sub
            cap = sub.loc[sig_sub == 1, "fwd_ret"]

            # ROC-AUC
            try:
                from sklearn.metrics import roc_auc_score
                auc_val = roc_auc_score(y_sub, p_sub_vals)
            except:
                auc_val = np.nan

            # Hit rate, return, Sharpe
            hit = (cap > 0).mean() if len(cap) > 0 else np.nan
            avg_r = cap.mean() if len(cap) > 0 else np.nan
            std_r = cap.std() if len(cap) > 1 else np.nan
            sh = (avg_r / std_r * np.sqrt(252 / H_days)
                  ) if (std_r and std_r > 0) else np.nan

            crisis_results.append({
                "Period": period_name,
                "Model": f"{k}: {m['name']}",
                "AUC": auc_val,
                "Hit Rate": hit,
                "Avg Return": avg_r,
                "Sharpe": sh,
            })

    return pd.DataFrame(crisis_results)
