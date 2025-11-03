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
ci_consultas = confidence_interval_mean(data["Consultas_IA_semana"])
ci_tiempo = confidence_interval_mean(data["Tiempo_promedio_tarea"])
ci_remote = confidence_interval_proportion(data["Trabajo_remoto"])
ci_deadlines = confidence_interval_proportion(data["Entrega_plazos"])
ci_experience = confidence_interval_categorical(data["Nivel_experiencia"])

print("\n--- Confidence interval ---")
print_confidence_interval("95% CI Weekly AI Queries (Z)", ci_consultas)
print_confidence_interval("95% CI Average Task Time (minutes) (Z)", ci_tiempo)
print_confidence_interval("95% CI Remote Work (Z)", ci_remote)
print_confidence_interval("95% CI On-Time Delivery (Z)", ci_deadlines)
for level, (p, lower, upper) in ci_experience.items():
    print(f"95% CI {level} = ({lower:.3f}, {upper:.3f})")


numeric_vars = ["Consultas_IA_semana", "Tiempo_promedio_tarea"]
binary_vars = ["Trabajo_remoto", "Entrega_plazos"]
categorical_vars = ["Nivel_experiencia"]
ci_data_compact = []

# Variables numéricas (media)
for var in numeric_vars:
    ci_low, ci_high = confidence_interval_mean(data[var])
    mean_val = data[var].mean()
    ci_data_compact.append([var, f"{mean_val:.2f}", f"{ci_low:.3f} – {ci_high:.3f}"])

# Variables binarias (proporción)
for var in binary_vars:
    ci_low, ci_high = confidence_interval_proportion(data[var])
    prop_val = data[var].mean()
    ci_data_compact.append([var, f"{prop_val:.4f}", f"{ci_low:.3f} – {ci_high:.3f}"])

# Variables categóricas (proporción por categoría)
for var in categorical_vars:
    ci_dict = confidence_interval_categorical(data[var])
    for cat, (p_hat, ci_low, ci_high) in ci_dict.items():
        ci_data_compact.append([f"{var} – {cat}", f"{p_hat:.3f}", f"{ci_low:.3f} – {ci_high:.3f}"])

# Crear DataFrame
ci_table_compact = pd.DataFrame(ci_data_compact, columns=["Variable", "Media / Proporción", "IC 95%"])

# Mostrar cuadro compacto
print("\n--- Cuadro Compacto de Intervalos de Confianza ---")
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

