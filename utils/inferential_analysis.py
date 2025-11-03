#!/usr/bin/env python3
import numpy as np
import pandas as pd
from scipy import stats

# -------------------------
# Confidence Intervals
# -------------------------

def confidence_interval_mean(series: pd.Series, confidence=0.95):
    """
    Confidence interval for the mean using normal approximation (Z) if n > 30.
    Returns (ci_lower, ci_upper) as floats.
    """
    series = series.dropna()
    n = len(series)
    mean = series.mean()
    std = series.std(ddof=1)  # sample standard deviation
    z_score = stats.norm.ppf(0.5 + confidence / 2)
    margin_error = z_score * (std / np.sqrt(n))
    ci_low = mean - margin_error
    ci_high = mean + margin_error
    return float(ci_low), float(ci_high)


def confidence_interval_proportion(series: pd.Series, confidence=0.95):
    """
    Confidence interval for a proportion (0/1 series) using normal approximation.
    Returns (ci_lower, ci_upper) as floats.
    """
    series = series.dropna()
    n = len(series)
    p = series.mean()
    se = np.sqrt(p * (1 - p) / n)
    z = stats.norm.ppf(0.5 + confidence / 2)
    ci_low = p - z * se
    ci_high = p + z * se
    return float(ci_low), float(ci_high)

def confidence_interval_categorical(series: pd.Series, confidence=0.95):
    """
    Confidence intervals for the proportions of each category in a categorical variable.
    
    Parameters:
        series (pd.Series): categorical variable
        confidence (float): confidence level (default 0.95)
    
    Returns:
        dict: keys = categories, values = (proportion, ci_lower, ci_upper)
    """
    series = series.dropna()
    n = len(series)
    z = stats.norm.ppf(0.5 + confidence / 2)
    props = series.value_counts(normalize=True)
    ci_dict = {}
    
    for category, p_hat in props.items():
        se = np.sqrt(p_hat * (1 - p_hat) / n)
        ci_low = max(0, p_hat - z * se)
        ci_high = min(1, p_hat + z * se)
        ci_dict[category] = (p_hat, ci_low, ci_high)
    
    return ci_dict


def confidence_summary_compact(df, numeric_vars=None, binary_vars=None, categorical_vars=None, confidence=0.95):
    """
    Genera un DataFrame resumen con media/proporción y su IC 95% en formato compacto 'lower – upper'.

    Args:
        df (pd.DataFrame): dataset
        numeric_vars (list): columnas cuantitativas
        binary_vars (list): columnas binarias 0/1
        categorical_vars (list): columnas categóricas
        confidence (float): nivel de confianza (default 0.95)

    Returns:
        pd.DataFrame: resumen con columnas ['Variable', 'Media/Proporción', 'IC 95%']
    """
    resumen = []

    # Variables numéricas
    if numeric_vars:
        for var in numeric_vars:
            ci_low, ci_high = confidence_interval_mean(df[var], confidence)
            media = df[var].mean()
            resumen.append([var, f"{media:.2f}", f"{ci_low:.3f} – {ci_high:.3f}"])

    # Variables binarias
    if binary_vars:
        for var in binary_vars:
            ci_low, ci_high = confidence_interval_proportion(df[var], confidence)
            prop = df[var].mean()
            resumen.append([var, f"{prop:.3f}", f"{ci_low:.3f} – {ci_high:.3f}"])

    # Variables categóricas
    if categorical_vars:
        for var in categorical_vars:
            ci_dict = confidence_interval_categorical(df[var], confidence)
            for category, (p_hat, ci_low, ci_high) in ci_dict.items():
                resumen.append([f"{var} – {category}", f"{p_hat:.3f}", f"{ci_low:.3f} – {ci_high:.3f}"])

    return pd.DataFrame(resumen, columns=['Variable', 'Media/Proporción', 'IC 95%'])