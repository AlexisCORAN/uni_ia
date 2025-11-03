#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from utils.descriptive_analysis import calculate_descriptive_stats, generate_frequency_table
from utils.inferential_analysis import confidence_interval_mean, confidence_interval_proportion, confidence_interval_categorical
from utils.printing import print_confidence_interval
from utils.sampling_distribution import prob_diff_means_reduction
from utils.sampling_distribution import sampling_distribution_proportion
from utils.sampling_distribution import sampling_distribution_mean
from utils.inferential_analysis import confidence_summary_compact

# -------------------------
# Load Dataset
# -------------------------
def load_data(filepath):
    data = pd.read_csv(filepath)
    # Ensure correct data types and handle missing values
    data["Consultas_IA_semana"] = pd.to_numeric(data["Consultas_IA_semana"], errors="coerce")
    data["Tiempo_promedio_tarea"] = pd.to_numeric(data["Tiempo_promedio_tarea"], errors="coerce")
    data["Trabajo_remoto"] = data["Trabajo_remoto"].astype(int)
    data["Entrega_plazos"] = data["Entrega_plazos"].astype(int)
    data = data.dropna()  # Remove rows with NaN values
    return data

# -------------------------
# Descriptive Statistics
# -------------------------
def print_descriptive_statistics(data):
    numeric_vars = ["Consultas_IA_semana", "Tiempo_promedio_tarea"]
    desc_table = calculate_descriptive_stats(data[numeric_vars])
    print("Descriptive Statistics:\n", desc_table.to_markdown())


# -------------------------
# Hypothesis 1: Mean of Consultas_IA_semana and threshold of 20 (One-sample t-test)
# -------------------------
def hypothesis_mean_of_IA_queries(data, alpha=0.05):
    """
    H₀: μ ≥ 20  (el promedio de consultas es mayor o igual a 20)
    H₁: μ < 20  (el promedio de consultas es menor que 20)
    """
    threshold = 20
    sample = data["Consultas_IA_semana"].dropna()

    n = len(sample)
    sample_mean = np.mean(sample)
    sample_std = np.std(sample, ddof=1)

    # Prueba t de una muestra
    t_stat, p_value_two_tailed = stats.ttest_1samp(sample, threshold)

    # Convertimos a prueba unilateral (cola izquierda)
    p_value_one_tailed = p_value_two_tailed / 2 if t_stat < 0 else 1 - p_value_two_tailed / 2

    print("\n--- Prueba de Hipótesis: Media de Consultas de IA ---")
    print(f"H₀: μ ≥ {threshold}")
    print(f"H₁: μ < {threshold}")
    print(f"Media muestral: {sample_mean:.3f}")
    print(f"Desv. estándar muestral: {sample_std:.3f}")
    print(f"t = {t_stat:.4f}")
    print(f"p (una cola) = {p_value_one_tailed:.6f}")

    if p_value_one_tailed < alpha:
        print(f"Se rechaza H₀ → El promedio de consultas es significativamente menor que {threshold}.")
    else:
        print(f" No se rechaza H₀ → No hay evidencia de que el promedio sea menor que {threshold}.")

# -------------------------
# Hypothesis 2: Use of AI and Average Task Time (Welch's t-test)
# -------------------------
def hypothesis_use_of_ai(data, alpha=0.05):
    # Filtrar los datos para obtener solo los grupos de Bajo uso de IA (1) y Alto uso de IA (3)
    data_filtered = data[data["Grupo_IA"].isin([1, 3])]  # Bajo uso de IA (Grupo 1) y Alto uso de IA (Grupo 3)
    group1 = data_filtered[data_filtered["Grupo_IA"] == 1]  # Bajo uso de IA
    group3 = data_filtered[data_filtered["Grupo_IA"] == 3]  # Alto uso de IA

    n1 = group1.shape[0]
    n3 = group3.shape[0]
    
    # Realizamos la prueba t de Welch (sin asumir varianzas iguales)
    t_stat, p_value = stats.ttest_ind(group1["Tiempo_promedio_tarea"], group3["Tiempo_promedio_tarea"], equal_var=False)

    # Imprimir los resultados en el formato solicitado
    print("\n--- Prueba de Hipótesis: Comparación de tiempo promedio de tarea ---")
    print("H₀: μ₁ ≥ μ₃ (La media de tiempo de tarea entre los grupos de bajo uso de IA es mayor o igual que la del grupo de alto uso de IA)")
    print("H₁: μ₁ < μ₃ (La media de tiempo de tarea entre los grupos de bajo uso de IA es mayor que la del grupo de alto uso de IA)")

    # Imprimir las medias y desviaciones estándar
    print(f"\nMedia grupo 1 (Bajo uso IA): {group1['Tiempo_promedio_tarea'].mean():.3f} (n={n1})")
    print(f"Media grupo 3 (Alto uso IA): {group3['Tiempo_promedio_tarea'].mean():.3f} (n={n3})")
    print(f"Desviación estándar grupo 1: {group1['Tiempo_promedio_tarea'].std():.3f}")
    print(f"Desviación estándar grupo 3: {group3['Tiempo_promedio_tarea'].std():.3f}")
    print(f"t = {t_stat:.4f}")
    print(f"p (bilateral) = {p_value:.6f}")

    # Tomar la decisión según el p-valor
    if p_value < alpha:
        print("Se rechaza H₀ → Existe evidencia estadística de que la media de tiempo de tarea entre los grupos de bajo y alto uso de IA son significativamente diferentes.")
    else:
        print("No se rechaza H₀ → No hay evidencia suficiente para afirmar que las medias de tiempo de tarea entre los grupos son diferentes.")


# -------------------------
# Hypothesis 3: Remote Work and On-time Delivery (Z-test for proportions)
# -------------------------
def hypothesis_remote_work_and_on_time_delivery(data, alpha=0.05):
    # Proporción de entregas a tiempo para trabajadores presenciales y remotos
    remote_group = data[data["Trabajo_remoto"] == 1]  # Trabajadores remotos
    non_remote_group = data[data["Trabajo_remoto"] == 0]  # Trabajadores presenciales

    p_remote = remote_group["Entrega_plazos"].mean()  # Proporción de entregas a tiempo (trabajadores remotos)
    p_non_remote = non_remote_group["Entrega_plazos"].mean()  # Proporción de entregas a tiempo (trabajadores presenciales)

    # Error estándar de la diferencia de proporciones
    se = np.sqrt((p_remote * (1 - p_remote) / len(remote_group)) + (p_non_remote * (1 - p_non_remote) / len(non_remote_group)))

    # Estadístico Z para la diferencia de proporciones
    z_stat = (p_non_remote - p_remote) / se  # Cambié el orden para que refleje p1 >= p2
    p_value_prop = 1 - stats.norm.cdf(np.abs(z_stat))  # p-value unilateral

    # Imprimir los resultados en el formato solicitado
    print("\n--- Prueba de Hipótesis: Trabajo presencial vs trabajo remoto y entregas a tiempo ---")
    print("H₀: p₁ ≥ p₂ (La proporción de entregas a tiempo de los trabajadores presenciales es mayor o igual que la de los trabajadores remotos)")
    print("H₁: p₁ < p₂ (La proporción de entregas a tiempo de los trabajadores presenciales es menor que la de los trabajadores remotos)")
    print(f"\nProporción grupo 1 (Trabajo presencial): {p_non_remote:.3f}")
    print(f"Proporción grupo 2 (Trabajo remoto): {p_remote:.3f}")
    print(f"Error estándar: {se:.4f}")
    print(f"z = {z_stat:.4f}")
    print(f"p (unilateral) = {p_value_prop:.6f}")

    # Tomamos decisión según el p-valor
    if p_value_prop < alpha:
        print("Se rechaza H₀ → Los trabajadores presenciales tienen una proporción significativamente menor de entregas a tiempo que los trabajadores remotos.")
    else:
        print("No se rechaza H₀ → No hay evidencia suficiente para afirmar que los trabajadores presenciales tienen una proporción menor de entregas a tiempo que los trabajadores remotos.")

# -------------------------
# Hypothesis 4: One-sample proportion test against p0 = 0.6
# -------------------------
def hypothesis_proportion(data, alpha=0.05, p0=0.6):
    """
    H₀: p = p0  (La proporción de entregas a tiempo es igual a p0)
    H₁: p ≠ p0  (La proporción de entregas a tiempo difiere de p0)
    """
    # Consideramos todos los desarrolladores
    sample = data["Entrega_plazos"].dropna()
    n = len(sample)
    x = sample.sum()  # número de éxitos (entregas a tiempo)

    # Proporción muestral
    p_hat = x / n

    # Error estándar bajo H0
    se = np.sqrt(p0 * (1 - p0) / n)

    # Estadístico z
    z_stat = (p_hat - p0) / se

    # p-valor bilateral
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    # Imprimir resultados con formato específico
    print("\n--- Prueba de Hipótesis: Proporción de entregas a tiempo vs 70% ---")
    print(f"H₀: p = {p0} (La proporción de entregas a tiempo es igual a {p0*100:.0f}%)")
    print(f"H₁: p ≠ {p0} (La proporción de entregas a tiempo difiere de {p0*100:.0f}%)")
    print(f"Proporción muestral: {p_hat:.3f}")
    print(f"Error estándar: {se:.4f}")
    print(f"Z = {z_stat:.4f}")
    print(f"p-valor bilateral = {p_value:.6f}")

    # Decisión según el p-valor
    if p_value < alpha:
        print(f"Se rechaza H₀ → La proporción de entregas a tiempo difiere significativamente de {p0*100:.0f}%")
    else:
        print(f"No se rechaza H₀ → No hay evidencia para afirmar que la proporción difiere de {p0*100:.0f}%")


# -------------------------
# Normality Test using classical KS
# -------------------------
def normality_test_ks_classic(data, alpha=0.05):
    """
    Prueba de normalidad usando KS clásico para variables numéricas.
    Normaliza los datos usando media y desviación muestral.
    """
    numeric_vars = ["Consultas_IA_semana", "Tiempo_promedio_tarea"]

    for var in numeric_vars:
        sample = data[var].dropna()
        # Normalizamos con media y std muestral
        sample_norm = (sample - np.mean(sample)) / np.std(sample, ddof=1)
        ks_stat, p_value = stats.kstest(sample_norm, 'norm')

        print(f"\n--- Prueba de Normalidad KS clásico para {var} ---")
        print(f"Estadístico KS = {ks_stat:.4f}")
        print(f"p-valor = {p_value:.6f}")
        if p_value > alpha:
            print("No se rechaza H₀ → Los datos podrían seguir una distribución normal")
        else:
            print("Se rechaza H₀ → Los datos NO siguen una distribución normal")

def nonparametric_tests(data, alpha=0.05):
    """
    Realiza pruebas no paramétricas y muestra los resultados en formato detallado
    similar a tus pruebas de hipótesis existentes.
    """
    print("\n==================== Pruebas No Paramétricas ====================")

    # 1️⃣ Mann-Whitney U (dos grupos independientes)
    group1 = data[data["Grupo_IA"] == 1]["Tiempo_promedio_tarea"].dropna()
    group3 = data[data["Grupo_IA"] == 3]["Tiempo_promedio_tarea"].dropna()
    u_stat, p_value = stats.mannwhitneyu(group1, group3, alternative='two-sided')

    print("\n--- Prueba de Hipótesis: Tiempo promedio de tarea entre Grupo_IA 1 y 3 ---")
    print("H₀: Las distribuciones de Tiempo_promedio_tarea son iguales entre los grupos")
    print("H₁: Las distribuciones de Tiempo_promedio_tarea difieren entre los grupos")
    print(f"Media grupo 1: {group1.mean():.3f}, n={len(group1)}")
    print(f"Media grupo 3: {group3.mean():.3f}, n={len(group3)}")
    print(f"U = {u_stat:.4f}")
    print(f"p-valor bilateral = {p_value:.6f}")
    if p_value < alpha:
        print("Se rechaza H₀ → Hay diferencia significativa entre los grupos")
    else:
        print("No se rechaza H₀ → No hay evidencia de diferencia significativa")

    # 2️⃣ Kruskal-Wallis (más de dos grupos independientes)
    groups = [data[data["Grupo_IA"]==i]["Tiempo_promedio_tarea"].dropna() for i in [1,2,3]]
    h_stat, p_value = stats.kruskal(*groups)
    print("\n--- Prueba de Hipótesis: Tiempo promedio de tarea entre los 3 grupos de IA ---")
    print("H₀: Las distribuciones de Tiempo_promedio_tarea son iguales entre los 3 grupos")
    print("H₁: Al menos un grupo difiere en la distribución")
    for i, g in enumerate(groups, start=1):
        print(f"Media grupo {i}: {g.mean():.3f}, n={len(g)}")
    print(f"H = {h_stat:.4f}")
    print(f"p-valor bilateral = {p_value:.6f}")
    if p_value < alpha:
        print("Se rechaza H₀ → Al menos un grupo difiere significativamente")
    else:
        print("No se rechaza H₀ → No hay evidencia de diferencias significativas")

    # 3️⃣ Chi-cuadrado de independencia (categorías)
    contingency = pd.crosstab(data["Trabajo_remoto"], data["Entrega_plazos"])
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
    print("\n--- Prueba de Hipótesis: Trabajo_remoto vs Entrega_plazos ---")
    print("H₀: Las variables Trabajo_remoto y Entrega_plazos son independientes")
    print("H₁: Existe asociación entre Trabajo_remoto y Entrega_plazos")
    print("Tabla de contingencia observada:\n", contingency.to_markdown())
    print(f"Chi2 = {chi2:.4f}, dof = {dof}")
    print(f"p-valor bilateral = {p_value:.6f}")
    if p_value < alpha:
        print("Se rechaza H₀ → Existe asociación significativa entre las variables")
    else:
        print("No se rechaza H₀ → No hay evidencia de asociación significativa")

# -------------------------
# Main Function to Run All Tests and Print Results
# -------------------------
def main():
    data = load_data("dataset_uso_IA_final.csv")
    
    # Descriptive statistics
    print_descriptive_statistics(data)

    # Normality test
    normality_test_ks_classic(data)
    # Confidence Intervals
    numeric_vars = ["Consultas_IA_semana", "Tiempo_promedio_tarea"]
    binary_vars = ["Trabajo_remoto", "Entrega_plazos"]
    categorical_vars = ["Nivel_experiencia"]

    ci_table_compact = confidence_summary_compact(data, numeric_vars=numeric_vars, binary_vars=binary_vars, categorical_vars=categorical_vars)
    print("\nConfidence Intervals: Compact Summary")
    print(ci_table_compact.to_markdown(index=False))

    # Hypothesis Tests
    hypothesis_mean_of_IA_queries(data)
    hypothesis_use_of_ai(data)
    hypothesis_remote_work_and_on_time_delivery(data)
    hypothesis_proportion(data, p0=0.7)

    nonparametric_tests(data)

if __name__ == "__main__":
    main()
