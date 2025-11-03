#!/usr/bin/env python3
import numpy as np
from scipy import stats

def prob_diff_means_reduction(data, var, group_col, group1, group2, delta, verbose=True):
    # Filtrar
    g1 = data[data[group_col] == group1][var].dropna()  # High IA
    g2 = data[data[group_col] == group2][var].dropna()  # Low IA

    mean1, mean2 = g1.mean(), g2.mean()
    std1, std2 = g1.std(ddof=1), g2.std(ddof=1)
    n1, n2 = len(g1), len(g2)

    diff = mean2 - mean1  # Low - High
    se_diff = np.sqrt((std1**2 / n1) + (std2**2 / n2))

    # df Welch
    num = (std1**2 / n1 + std2**2 / n2)**2
    den = ((std1**2 / n1)**2 / (n1 - 1)) + ((std2**2 / n2)**2 / (n2 - 1))
    df = num / den

    # t argument corrected: (delta - diff)/SE
    t_arg = (delta - diff) / se_diff

    # Probabilidad P(diff >= delta)
    prob_reduction = stats.t.sf(t_arg, df)  # sf(u) = 1 - cdf(u)

    if verbose:
        print("\n---- Estadísticas del grupo ----")
        print(f"Mean group1 (High IA): {mean1:.6f}, std: {std1:.6f}, n: {n1}")
        print(f"Mean group2 (Low  IA): {mean2:.6f}, std: {std2:.6f}, n: {n2}")
        print(f"Diferencia (Low - High): {diff:.6f} minutos")
        print(f"SE diferencia: {se_diff:.6f}, df (Welch): {df:.3f}")
        print(f"t-argument (delta - diff) / SE: {t_arg:.6f}")
        print(f"Probabilidad P(diff >= {delta}): {prob_reduction:.6f}")

    return {
        "mean_high": mean1, "mean_low": mean2,
        "diff": diff, "se_diff": se_diff,
        "t_arg": t_arg, "df": df,
        "prob_reduction": prob_reduction
    }

def sampling_distribution_proportion(data, var, threshold=0.5):
    """
    Estimates the probability that the sample proportion exceeds a given threshold
    using the normal approximation of the sampling distribution of a proportion.

    Parameters:
        data (pd.DataFrame): dataset containing the variable
        var (str): column name of the 0/1 variable
        threshold (float): value to compare the sample proportion against (default 0.5)

    Returns:
        p_value (float): probability that sample proportion > threshold
    """
    series = data[var].dropna()
    n = len(series)
    p_hat = series.mean()  # sample proportion
    se = np.sqrt(p_hat * (1 - p_hat) / n)  # standard error

    # Z-score for threshold
    z = (threshold - p_hat) / se

    # Probability that proportion > threshold
    p_value = 1 - stats.norm.cdf(z)
    return float(p_value)


def sampling_distribution_mean(data, var, threshold):
    series = data[var].dropna()
    n = len(series)
    sample_mean = series.mean()
    sample_std = series.std(ddof=1)
    se = sample_std / np.sqrt(n)
    z = (threshold - sample_mean) / se
    p_value = 1 - stats.norm.cdf(z)
    return float(p_value), sample_mean, sample_std, z
