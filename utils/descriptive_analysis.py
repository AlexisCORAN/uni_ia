#!/usr/bin/env python3
"""
--------------------------
descriptive_analysis.py
--------------------------
Functions for descriptive statistics and frequency tables.
"""

import pandas as pd
import numpy as np
from scipy import stats


def calculate_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute descriptive statistics (mean, median, mode, std, etc.)
    for all numeric columns in a DataFrame.
    """
    if df.empty:
        raise ValueError("The DataFrame is empty.")
    
    numeric_cols = df.select_dtypes(include=[np.number])
    if numeric_cols.empty:
        raise ValueError("No numeric columns found.")
    
    results = {}
    for col in numeric_cols.columns:
        series = numeric_cols[col].dropna()
        n = series.count()
        mean = series.mean()
        median = series.median()
        mode = series.mode().iloc[0] if not series.mode().empty else np.nan
        std = series.std()
        min_val = series.min()
        max_val = series.max()

        if n > 1:
            sem = stats.sem(series)
            ci_low, ci_high = stats.t.interval(0.95, n - 1, loc=mean, scale=sem)
        else:
            ci_low, ci_high = (np.nan, np.nan)
            
        results[col] = {
            "n": n,
            "Media": mean,
            "Mediana": median,
            "Moda": mode,
            "Desviación Estándar": std,
            "Mínimo": min_val,
            "Máximo": max_val,
        }


    order = [
        "n", "Media", "Mediana", "Moda", "Desviación Estándar",
        "Mínimo", "Máximo",
    ]
    # "IC 95% Inferior", "IC 95% Superior"
    return pd.DataFrame(results).reindex(order).round(2)


def generate_frequency_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Generate a frequency table (absolute and percentage) for a categorical or binary column.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")
    
    freq = df[column].value_counts().sort_index()
    percent = (freq / len(df) * 100).round(2)
    table = pd.DataFrame({
        "Frecuencia": freq,
        "Porcentaje (%)": percent
    })
    return table
