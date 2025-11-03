#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np
from utils.descriptive_analysis import calculate_descriptive_stats, generate_frequency_table
from utils.inferential_analysis import (
    confidence_interval_mean, confidence_interval_proportion, confidence_interval_categorical
)
from utils.printing import print_confidence_interval
from utils.sampling_distribution import prob_diff_means_reduction
from utils.sampling_distribution import sampling_distribution_proportion
from utils.sampling_distribution import sampling_distribution_mean
from utils.inferential_analysis import confidence_summary_compact


# -------------------------
# Load dataset
# -------------------------
# data = pd.read_csv("data/datos_desarrolladores.csv")
data = pd.read_csv("dataset_uso_IA_final.csv")
# Ensure correct data types
data["Consultas_IA_semana"] = pd.to_numeric(data["Consultas_IA_semana"], errors="coerce")
data["Tiempo_promedio_tarea"] = pd.to_numeric(data["Tiempo_promedio_tarea"], errors="coerce")
data["Trabajo_remoto"] = data["Trabajo_remoto"].astype(int)
data["Entrega_plazos"] = data["Entrega_plazos"].astype(int)
data = data.dropna()

# -------------------------
# Descriptive statistics
# -------------------------
numeric_vars = ["Consultas_IA_semana", "Tiempo_promedio_tarea"]
desc_table = calculate_descriptive_stats(data[numeric_vars])
print("Descriptive Statistics:\n", desc_table.to_markdown())

print("\nRemote Work Frequency:\n", generate_frequency_table(data, "Trabajo_remoto").to_markdown(index=False))
print("\nOn-Time Delivery Frequency:\n", generate_frequency_table(data, "Entrega_plazos").to_markdown(index=False))

# -------------------------
# Confidence intervals (Z)
# -------------------------
numeric_vars = ["Consultas_IA_semana", "Tiempo_promedio_tarea"]
binary_vars = ["Trabajo_remoto", "Entrega_plazos"]
categorical_vars = ["Nivel_experiencia"]

ci_table_compact = confidence_summary_compact(
    data,
    numeric_vars=numeric_vars,
    binary_vars=binary_vars,
    categorical_vars=categorical_vars
)

print("\nConfidence Intervals: Compact Summary")
print(ci_table_compact.to_markdown(index=False))

# -------------------------
# Sampling Distribution: Difference of Means (T-test)
# -------------------------
data_filtered = data[data["Grupo_IA"].isin([1, 3])]  # 1: Low IA, 3: High IA
delta = 30 # High IA - Low IA ≤ 30

prob_diff_means_reduction(
    data_filtered,
    var="Tiempo_promedio_tarea",
    group_col="Grupo_IA",
    group1=3,  # High IA
    group2=1,  # Low IA
    delta=delta
)

# -------------------------
# Sampling Distribution: Proportion
# -------------------------
prob_more_50 = sampling_distribution_proportion(data, "Entrega_plazos", threshold=0.5)
print("\n--- Sampling Distribution: Proportion ---")
print(f"Probability that more than 50% of developers meet deadlines: {prob_more_50:.3f}")


# -------------------------
# Sampling Distribution: Mean of Consultas_IA_semana
# -------------------------

threshold_ia = 20
p_mean_exceeds, sample_mean, sample_std, z_score = sampling_distribution_mean(
    data, "Consultas_IA_semana", threshold_ia
)

print("\n--- Sampling Distribution: Mean of Weekly IA Queries ---")
print(f"Sample mean: {sample_mean:.2f}")
print(f"Sample standard deviation: {sample_std:.2f}")
print(f"Z-score for threshold {threshold_ia}: {z_score:.2f}")
print(f"Probability that sample mean > {threshold_ia}: {p_mean_exceeds:.12f}")


from scipy import stats

# Filtrar los datos para el grupo de bajo uso de IA y alto uso de IA
grupo_bajo = data_filtered[data_filtered["Grupo_IA"] == 1]["Tiempo_promedio_tarea"]
grupo_alto = data_filtered[data_filtered["Grupo_IA"] == 3]["Tiempo_promedio_tarea"]

# Realizar la prueba t de Student para dos muestras independientes
t_stat, p_value = stats.ttest_ind(grupo_bajo, grupo_alto, equal_var=True)  # Asumimos varianzas iguales

# Nivel de significancia
alpha = 0.05

# Mostrar los resultados
print("\n--- Prueba t de dos muestras independientes ---")
print(f'Estadístico t: {t_stat:.4f}')
print(f'Valor p: {p_value:.4f}')

# Toma de decisión
if p_value < alpha:
    print("Rechazamos la hipótesis nula: El uso de IA reduce significativamente el tiempo promedio de tarea.")
else:
    print("No rechazamos la hipótesis nula: No hay diferencia significativa en el tiempo promedio de tarea.")
