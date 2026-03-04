"""
Statistical Testing

Bootstrap and Permutation tests for model comparison.
"""

import numpy as np
from sklearn.metrics import roc_auc_score
from .config import BOOTSTRAP_SAMPLES, PERMUTATION_SAMPLES, SEED, FEAT_M4


def bootstrap_test_hybrid_vs_tech(y_test, m3_prob, m5_prob, n_samples=None):
    """
    Bootstrap test: compare AUC of Hybrid (M5) vs Technical (M3) models.

    Tests H0: AUC(M5) = AUC(M3) vs H1: AUC(M5) > AUC(M3)

    Parameters
    ----------
    y_test : array-like
        True labels on test set
    m3_prob : array-like
        Predicted probabilities from M3 (Technical)
    m5_prob : array-like
        Predicted probabilities from M5 (Hybrid)
    n_samples : int, optional
        Number of bootstrap samples. Defaults to BOOTSTRAP_SAMPLES.

    Returns
    -------
    dict
        Results with keys: mean_delta, ci_low, ci_high, p_value, is_significant
    """
    if n_samples is None:
        n_samples = BOOTSTRAP_SAMPLES

    boot_diffs = []
    rng = np.random.RandomState(SEED)

    for _ in range(n_samples):
        # Resample with replacement
        idx = rng.choice(len(y_test), size=len(y_test), replace=True)
        y_b = y_test.values[idx] if hasattr(y_test, 'values') else y_test[idx]

        # Skip degenerate resamples
        if len(np.unique(y_b)) < 2:
            continue

        auc_hybrid = roc_auc_score(y_b, m5_prob[idx])
        auc_tech = roc_auc_score(y_b, m3_prob[idx])
        boot_diffs.append(auc_hybrid - auc_tech)

    boot_diffs = np.array(boot_diffs)
    ci_low, ci_high = np.percentile(boot_diffs, [2.5, 97.5])

    return {
        "mean_delta": boot_diffs.mean(),
        "std_delta": boot_diffs.std(),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_pos": (boot_diffs > 0).mean(),
        "is_significant": ci_low > 0,
    }


def permutation_test_astro_features(y_test, test_df, FEAT_M4_list, FEAT_M5_list, rf5, n_samples=None):
    """
    Permutation test: shuffle astro features and measure AUC drop.

    Tests H0: Astro features are not predictive

    Parameters
    ----------
    y_test : array-like
        True labels on test set
    test_df : pd.DataFrame
        Test set features
    FEAT_M4_list : list
        Astro feature column names
    FEAT_M5_list : list
        Hybrid feature column names
    rf5 : RandomForestClassifier
        Trained M5 (Hybrid) model
    n_samples : int, optional
        Number of permutations. Defaults to PERMUTATION_SAMPLES.

    Returns
    -------
    dict
        Results with keys: observed_auc, mean_perm_auc, auc_drop, p_value, is_significant
    """
    if n_samples is None:
        n_samples = PERMUTATION_SAMPLES

    # Compute observed AUC
    observed_auc = roc_auc_score(
        y_test, rf5.predict_proba(test_df[FEAT_M5_list])[:, 1])

    perm_aucs = []
    rng = np.random.RandomState(SEED)

    for i in range(n_samples):
        # Permute astro features
        test_perm = test_df.copy()
        rng_p = np.random.RandomState(SEED + i)

        for col in FEAT_M4_list:
            test_perm[col] = rng_p.permutation(test_perm[col].values)

        p_prob = rf5.predict_proba(test_perm[FEAT_M5_list])[:, 1]
        perm_aucs.append(roc_auc_score(y_test, p_prob))

    perm_aucs = np.array(perm_aucs)
    p_value = (perm_aucs >= observed_auc).mean()

    return {
        "observed_auc": observed_auc,
        "mean_perm_auc": perm_aucs.mean(),
        "std_perm_auc": perm_aucs.std(),
        "auc_drop": observed_auc - perm_aucs.mean(),
        "p_value": p_value,
        "is_significant": p_value < 0.05,
    }
