#!/usr/bin/env python3

# =====================================================
# SIMULACIÓN DE DATASET: EFECTO DEL USO DE IA EN TIEMPO PROMEDIO POR TAREA
# =====================================================

import numpy as np
import pandas as pd


np.random.seed(42)


n = 380


niveles_experiencia = np.random.choice(
    ["Junior", "Semi-senior", "Senior"],
    size=n,
    p=[0.30, 0.45, 0.25]
)


trabajo_remoto = np.random.choice(
    [1, 0],   # 1 = remoto
    size=n,
    p=[0.47, 0.53]
)


grupos_ia = np.random.choice(
    [1, 2, 3],  # CAMBIO: usar números en lugar de strings
    size=n,
    p=[0.33, 0.34, 0.33]
)

# Inicializar vectores
consultas_ia = np.zeros(n)
tiempo_tarea = np.zeros(n)


for i, grupo in enumerate(grupos_ia):
    if grupo == 1:  # Bajo
        consultas_ia[i] = np.random.normal(10, 2)
        tiempo_tarea[i] = np.random.normal(285, 20)
    elif grupo == 2:  # Moderado
        consultas_ia[i] = np.random.normal(16, 3)
        tiempo_tarea[i] = np.random.normal(235, 18)
    else:  # 3 = Alto
        consultas_ia[i] = np.random.normal(22, 3)
        tiempo_tarea[i] = np.random.normal(250, 20)


consultas_ia = np.clip(consultas_ia, 5, 28)
tiempo_tarea = np.clip(tiempo_tarea, 200, 340)


entrega_plazos = []
for i in range(n):
    base_prob = 0.45
    # CAMBIO: ahora comparo con números
    if grupos_ia[i] == 2:  # Moderado
        base_prob += 0.15
    elif grupos_ia[i] == 3:  # Alto
        base_prob += 0.10

    if niveles_experiencia[i] == "Senior":
        base_prob += 0.10
    elif niveles_experiencia[i] == "Junior":
        base_prob -= 0.05

    entrega_plazos.append(1 if np.random.rand() < base_prob else 0)


df = pd.DataFrame({
    "ID": range(1, n + 1),
    "Nivel_experiencia": niveles_experiencia,
    "Trabajo_remoto": trabajo_remoto,
    "Grupo_IA": grupos_ia,
    "Consultas_IA_semana": consultas_ia.round(0).astype(int),
    "Tiempo_promedio_tarea": tiempo_tarea.round(1),
    "Entrega_plazos": entrega_plazos
})


# -----------------------------------------------------
# 8. Exportar a CSV
# -----------------------------------------------------
df.to_csv("dataset_uso_IA_final.csv", index=False)
print("\n Dataset generado exitosamente: dataset_uso_IA_final.csv")
