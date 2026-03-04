"""
Visualization Module

Generate all plots for analysis and save to outputs/figures/.
"""

from sklearn.metrics import roc_auc_score
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve,
    confusion_matrix, calibration_curve
)
from sklearn.inspection import permutation_importance

from .config import FIGURES_DIR, SEED


def setup_plotting():
    """Configure matplotlib and seaborn styles."""
    sns.set_theme(style="darkgrid", font_scale=1.05)
    plt.rcParams['figure.max_open_warning'] = 50
    os.makedirs(FIGURES_DIR, exist_ok=True)


def save_figure(fig, filename):
    """Save figure to outputs/figures/ with high quality."""
    filepath = os.path.join(FIGURES_DIR, filename)
    fig.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  📊 Saved: {filepath}")


def plot_roc_curves(y_test, models):
    """Figure 1: ROC Curves for all models."""
    fig, ax = plt.subplots(figsize=(10, 7))

    for k, m in models.items():
        fpr, tpr, _ = roc_curve(y_test, m["prob"])
        auc_score = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f'{k}: {m["name"]}  AUC={auc_score:.4f}',
                color=m["color"], ls=m["ls"], lw=2)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set(title="ROC Curves — All Models", xlabel="False Positive Rate",
           ylabel="True Positive Rate")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)

    save_figure(fig, "01_roc_curves.png")


def plot_precision_recall_curves(y_test, models):
    """Figure 2: Precision-Recall Curves."""
    fig, ax = plt.subplots(figsize=(10, 7))

    baseline_rate = y_test.mean()

    for k, m in models.items():
        if k in ("M1", "M2"):
            continue
        prec, rec, _ = precision_recall_curve(y_test, m["prob"])
        ax.plot(rec, prec, label=f'{k}: {m["name"]}', color=m["color"], lw=2)

    ax.axhline(baseline_rate, ls="--", color="gray", alpha=0.5,
               label=f"Baseline ({baseline_rate:.3f})")
    ax.set(title="Precision-Recall Curves",
           xlabel="Recall", ylabel="Precision")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    save_figure(fig, "02_precision_recall_curves.png")


def plot_confusion_matrices(y_test, models):
    """Figure 3: Confusion Matrix Heatmaps."""
    fig, axes = plt.subplots(1, 5, figsize=(24, 4))

    for ax, (k, m) in zip(axes, models.items()):
        cm = confusion_matrix(y_test, (m["prob"] > 0.5).astype(int))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", ax=ax,
                    xticklabels=["Pred 0", "Pred 1"],
                    yticklabels=["Act 0", "Act 1"])
        ax.set_title(f"{k}: {m['name']}", fontsize=10)

    fig.suptitle("Confusion Matrices — All Models", y=1.02, fontsize=14)
    save_figure(fig, "03_confusion_matrices.png")


def plot_calibration_curves(y_test, models):
    """Figure 4: Calibration Curves."""
    fig, ax = plt.subplots(figsize=(8, 7))

    for k, m in models.items():
        if k in ("M1", "M2"):
            continue
        frac_pos, mean_pred = calibration_curve(y_test, m["prob"], n_bins=10)
        ax.plot(mean_pred, frac_pos, "o-", label=f'{k}: {m["name"]}',
                color=m["color"], lw=2)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect calibration")
    ax.set(title="Calibration / Reliability Diagram",
           xlabel="Mean Predicted Probability", ylabel="Fraction of Positives")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    save_figure(fig, "04_calibration_curves.png")


def plot_feature_importance_m4(test_df, models):
    """Figure 5: Feature Importance — M4 (Astro-Only)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    rf4 = models["M4"]["rf"]
    feat_list = models["M4"]["feats"]

    # Tree-based importance
    imp4 = rf4.feature_importances_
    idx4 = np.argsort(imp4)
    colors4 = ["#d62728" if f in feat_list else "#1f77b4" for f in np.array(feat_list)[
        idx4]]
    ax1.barh(np.array(feat_list)[idx4], imp4[idx4], color=colors4)
    ax1.set_title("M4 Astro-Only — Tree-based Importance")

    # Permutation importance
    y_test = test_df["Target"]
    perm4 = permutation_importance(rf4, test_df[feat_list], y_test,
                                   n_repeats=10, random_state=SEED, n_jobs=-1)
    pidx4 = np.argsort(perm4.importances_mean)
    ax2.barh(np.array(feat_list)[pidx4], perm4.importances_mean[pidx4],
             xerr=perm4.importances_std[pidx4], color="#d62728")
    ax2.set_title("M4 Astro-Only — Permutation Importance")

    fig.suptitle("Feature Importance — Astro-Only Model", fontsize=13, y=1.02)
    save_figure(fig, "05_feature_importance_m4.png")


def plot_feature_importance_m5(test_df, models):
    """Figure 6: Feature Importance — M5 (Hybrid)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    rf5 = models["M5"]["rf"]
    feat_list = models["M5"]["feats"]
    feat_m4 = models["M4"]["feats"]

    # Tree-based importance
    imp5 = rf5.feature_importances_
    idx5 = np.argsort(imp5)
    colors5 = ["#d62728" if f in feat_m4 else "#1f77b4" for f in np.array(feat_list)[
        idx5]]
    ax1.barh(np.array(feat_list)[idx5], imp5[idx5], color=colors5)
    ax1.set_title("M5 Hybrid — Tree-based Importance")
    ax1.annotate("🔴 = Astro    🔵 = Technical", xy=(0.02, 0.95),
                 xycoords="axes fraction", fontsize=8, va="top")

    # Permutation importance
    y_test = test_df["Target"]
    perm5 = permutation_importance(rf5, test_df[feat_list], y_test,
                                   n_repeats=10, random_state=SEED, n_jobs=-1)
    pidx5 = np.argsort(perm5.importances_mean)
    colors5p = ["#d62728" if f in feat_m4 else "#1f77b4" for f in np.array(feat_list)[
        pidx5]]
    ax2.barh(np.array(feat_list)[pidx5], perm5.importances_mean[pidx5],
             xerr=perm5.importances_std[pidx5], color=colors5p)
    ax2.set_title("M5 Hybrid — Permutation Importance")
    ax2.annotate("🔴 = Astro    🔵 = Technical", xy=(0.02, 0.95),
                 xycoords="axes fraction", fontsize=8, va="top")

    fig.suptitle("Feature Importance — Hybrid Model (🔴 Astro  🔵 Technical)",
                 fontsize=13, y=1.02)
    save_figure(fig, "06_feature_importance_m5.png")


def plot_bootstrap_distribution(boot_diffs, ci_low, ci_high):
    """Figure 7: Bootstrap Distribution."""
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(boot_diffs, bins=50, color="#9467bd",
            edgecolor="white", alpha=0.85)
    ax.axvline(0, color="red", ls="--", lw=2, label="ΔAUC = 0")
    ax.axvline(boot_diffs.mean(), color="black", ls="-", lw=2,
               label=f"Mean = {boot_diffs.mean():.5f}")
    ax.axvline(ci_low, color="orange", ls=":",
               lw=1.5, label=f"2.5% = {ci_low:.5f}")
    ax.axvline(ci_high, color="orange", ls=":",
               lw=1.5, label=f"97.5% = {ci_high:.5f}")

    ax.set(title="Bootstrap Distribution — ΔAUC (Hybrid − Technical)",
           xlabel="ΔAUC (M5 − M3)", ylabel="Frequency")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    save_figure(fig, "07_bootstrap_distribution.png")


def plot_permutation_distribution(perm_aucs, observed_auc):
    """Figure 8: Permutation Test Distribution."""
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(perm_aucs, bins=30, color="#2ca02c", edgecolor="white", alpha=0.85,
            label="Permuted AUC (astro shuffled)")
    ax.axvline(observed_auc, color="red", ls="--", lw=2.5,
               label=f"Observed AUC = {observed_auc:.4f}")
    ax.axvline(perm_aucs.mean(), color="black", ls=":", lw=2,
               label=f"Mean Permuted = {perm_aucs.mean():.4f}")

    ax.set(title="Permutation Test — Astro Feature Significance",
           xlabel="ROC-AUC", ylabel="Frequency")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    save_figure(fig, "08_permutation_distribution.png")


def plot_equity_and_drawdown(test_df, models, H_days):
    """Figure 9: Equity Curve and Drawdown."""
    fig, (ax_eq, ax_dd) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    # Equity curve
    bnh_curve = test_df.groupby(level=0)["fwd_ret"].mean().cumsum()
    ax_eq.plot(bnh_curve.index, bnh_curve.values, "k--", alpha=0.5,
               label="Buy & Hold", lw=2)

    for k, m in models.items():
        curve = test_df.groupby(level=0)[f"sret_{k}"].mean().cumsum()
        ax_eq.plot(curve.index, curve.values, color=m["color"],
                   label=f'{k}: {m["name"]}', lw=1.5, ls=m["ls"])

    ax_eq.set(title="Cumulative Strategy Returns vs Buy-and-Hold",
              ylabel="Cumulative Return")
    ax_eq.legend(fontsize=8, ncol=2)
    ax_eq.grid(True, alpha=0.3)

    # Drawdown
    for k, m in models.items():
        curve = test_df.groupby(level=0)[f"sret_{k}"].mean().cumsum()
        dd = curve - curve.cummax()
        ax_dd.fill_between(dd.index, dd.values, alpha=0.3, color=m["color"],
                           label=f'{k}: {m["name"]}')

    ax_dd.set(title="Drawdown", ylabel="Drawdown", xlabel="Date")
    ax_dd.legend(fontsize=8, ncol=2)
    ax_dd.grid(True, alpha=0.3)

    save_figure(fig, "09_equity_and_drawdown.png")


def plot_return_distribution(test_df, models):
    """Figure 10: Return Distribution Histogram."""
    fig, ax = plt.subplots(figsize=(12, 5))

    for k, m in models.items():
        cap = test_df.loc[test_df[f"sig_{k}"] == 1, "fwd_ret"]
        if len(cap) > 0:
            ax.hist(cap, bins=60, alpha=0.35, color=m["color"],
                    label=f'{k}: {m["name"]} (n={len(cap):,})')

    ax.axvline(0, ls="--", color="red", lw=1.5, alpha=0.7)
    ax.set(title="Distribution of Captured 5-Day Returns",
           xlabel="Return", ylabel="Frequency")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    save_figure(fig, "10_return_distribution.png")


def plot_rolling_metrics(test_df, models, y_test, H_days):
    """Figure 11: Rolling Performance Metrics."""
    fig, (ax_ra, ax_rs, ax_rh) = plt.subplots(
        3, 1, figsize=(14, 12), sharex=True)
    win = 252

    # Rolling accuracy
    for k, m in models.items():
        correct = ((m["prob"] > 0.5).astype(int)
                   == y_test.values).astype(float)
        ser = pd.Series(correct, index=test_df.index)
        roll = ser.groupby(level=0).mean().rolling(win, min_periods=60).mean()
        ax_ra.plot(roll.index, roll.values, color=m["color"],
                   label=f'{k}: {m["name"]}', lw=1.5)

    ax_ra.axhline(0.5, ls="--", color="gray", alpha=0.5)
    ax_ra.set(title="Rolling 1-Year Accuracy", ylabel="Accuracy")
    ax_ra.legend(fontsize=7, ncol=2)
    ax_ra.grid(True, alpha=0.3)

    # Rolling Sharpe
    for k, m in models.items():
        daily = test_df.groupby(level=0)[f"sret_{k}"].mean()
        rmean = daily.rolling(win, min_periods=60).mean()
        rstd = daily.rolling(win, min_periods=60).std()
        rsharpe = (rmean / rstd * np.sqrt(252 / H_days)
                   ).replace([np.inf, -np.inf], np.nan)
        ax_rs.plot(rsharpe.index, rsharpe.values, color=m["color"],
                   label=f'{k}: {m["name"]}', lw=1.5)

    ax_rs.axhline(0, ls="--", color="gray", alpha=0.5)
    ax_rs.set(title="Rolling 1-Year Sharpe Ratio", ylabel="Sharpe")
    ax_rs.legend(fontsize=7, ncol=2)
    ax_rs.grid(True, alpha=0.3)

    # Rolling hit rate
    for k, m in models.items():
        sig_col = f"sig_{k}"
        daily_hits = test_df.groupby(level=0).apply(
            lambda x: (x.loc[x[sig_col] == 1, "fwd_ret"] > 0).mean()
            if (x[sig_col] == 1).any() else np.nan
        )
        roll_hit = daily_hits.rolling(win, min_periods=60).mean()
        ax_rh.plot(roll_hit.index, roll_hit.values, color=m["color"],
                   label=f'{k}: {m["name"]}', lw=1.5)

    ax_rh.axhline(0.5, ls="--", color="gray", alpha=0.5)
    ax_rh.set(title="Rolling 1-Year Hit Rate",
              ylabel="Hit Rate", xlabel="Date")
    ax_rh.legend(fontsize=7, ncol=2)
    ax_rh.grid(True, alpha=0.3)

    save_figure(fig, "11_rolling_metrics.png")


def plot_nakshatra_analysis(test_df, models):
    """Figure 12: Nakshatra Analysis."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))

    # Predicted vs actual by Nakshatra
    test_df["_prob_m5"] = models["M5"]["prob"]
    nak_pred = test_df.groupby("nak_raw")["_prob_m5"].mean()
    nak_real = test_df.groupby("nak_raw")["Target"].mean()

    w = 0.35
    x = np.arange(27)
    ax1.bar(x - w/2, nak_pred.reindex(x, fill_value=0), w,
            label="Avg Predicted Prob (M5)", color="#9467bd", alpha=0.75)
    ax1.bar(x + w/2, nak_real.reindex(x, fill_value=0), w,
            label="Actual Win Rate", color="#aaaaaa", alpha=0.6)
    ax1.set(xlabel="Nakshatra (0–26)", ylabel="Probability / Win Rate",
            title="Nakshatra vs Bullish Probability")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3, axis="y")

    # Heatmap
    nak_target = test_df.pivot_table(values="Target", index="Ticker",
                                     columns="nak_raw", aggfunc="mean")
    sns.heatmap(nak_target, cmap="RdYlGn", annot=False, ax=ax2,
                vmin=0.3, vmax=0.7, linewidths=0.5)
    ax2.set(title="Nakshatra × Ticker — Bullish Rate Heatmap",
            xlabel="Nakshatra", ylabel="Ticker")

    save_figure(fig, "12_nakshatra_analysis.png")


def plot_crisis_period_analysis(crisis_df):
    """Figure 13: Crisis Period Comparison."""
    if len(crisis_df) == 0:
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    metrics_to_plot = ["AUC", "Hit Rate", "Avg Return", "Sharpe"]

    for ax, metric in zip(axes.flat, metrics_to_plot):
        pivot = crisis_df.pivot(index="Period", columns="Model", values=metric)
        pivot.plot(kind="bar", ax=ax, rot=25, alpha=0.85)
        ax.set(title=f"Crisis Analysis — {metric}", ylabel=metric)
        ax.legend(fontsize=6, ncol=2)
        ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle("📊 Model Performance Across Market Regimes",
                 fontsize=15, y=1.02)
    save_figure(fig, "13_crisis_period_analysis.png")


def plot_ablation_comparison(y_test, models):
    """Figure 14: AUC Ablation Bar Chart."""
    fig, ax = plt.subplots(figsize=(10, 6))

    auc_vals = [roc_auc_score(y_test, models[k]["prob"])
                for k in ["M1", "M2", "M3", "M4", "M5"]]
    names = [f'{k}: {models[k]["name"]}' for k in [
        "M1", "M2", "M3", "M4", "M5"]]
    colors = [models[k]["color"] for k in ["M1", "M2", "M3", "M4", "M5"]]

    bars = ax.bar(names, auc_vals, color=colors,
                  alpha=0.85, edgecolor="white", lw=1.5)

    for b, v in zip(bars, auc_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.4f}",
                ha="center", fontsize=10, fontweight="bold")

    ax.set(title="Ablation Comparison — ROC-AUC Across All Models", ylabel="AUC")
    ax.set_ylim(min(auc_vals) - 0.05, max(auc_vals) + 0.05)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")

    save_figure(fig, "14_ablation_comparison.png")


def plot_future_projection(fut_df, threshold):
    """Figure 15: Future Probability Projection."""
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(fut_df.index, fut_df["Prob_Tech"], "o-", color="#1f77b4",
            label="M3: Technical", lw=2, markersize=5)
    ax.plot(fut_df.index, fut_df["Prob_Astro"], "D-", color="#d62728",
            label="M4: Astro-Only", lw=2, markersize=5)
    ax.plot(fut_df.index, fut_df["Prob_Hybrid"], "s-", color="#9467bd",
            label="M5: Hybrid", lw=2, markersize=6)

    ax.axhline(threshold, color="red", ls="--", lw=1.5,
               label=f"Threshold ({threshold})", alpha=0.7)
    ax.fill_between(fut_df.index, threshold, fut_df["Prob_Hybrid"],
                    where=fut_df["Prob_Hybrid"] >= threshold,
                    alpha=0.15, color="#9467bd")

    ax.set(title="Future Bullish Probability — Next 30 Days",
           ylabel="P(bullish)", xlabel="Date")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    save_figure(fig, "15_future_projection.png")
