#!/usr/bin/env python3
import numpy as np
from scipy import stats

# Datos proporcionados
media_1 = 290.695  # Media del grupo 1 (bajo uso IA)
media_3 = 249.667  # Media del grupo 3 (alto uso IA)
std_1 = 21.042     # Desviación estándar del grupo 1
std_3 = 21.309     # Desviación estándar del grupo 3
n1 = 130           # Tamaño del grupo 1
n3 = 122           # Tamaño del grupo 3
alpha = 0.05       # Nivel de significancia

# Cálculo de la estadística t
numerador = media_1 - media_3
denominador = np.sqrt((std_1**2 / n1) + (std_3**2 / n3))
t_stat = numerador / denominador

# Cálculo de los grados de libertad (df) usando la fórmula de Welch-Satterthwaite
df = ((std_1**2 / n1 + std_3**2 / n3) ** 2) / \
     ((std_1**2 / n1) ** 2 / (n1 - 1) + (std_3**2 / n3) ** 2 / (n3 - 1))

# Cálculo del p-valor (bilateral)
p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df))  # dos colas

# Cálculo de los puntos críticos
t_critical_upper = stats.t.ppf(1 - alpha/2, df)
t_critical_lower = stats.t.ppf(alpha/2, df)

# Mostrar resultados
print("--- Prueba de Hipótesis: Comparación de tiempo promedio de tarea ---")
print(f"H₀: μ₁ = μ₃ (Las medias de tiempo de tarea entre los grupos de bajo y alto uso de IA son iguales)")
print(f"H₁: μ₁ ≠ μ₃ (Las medias de tiempo de tarea entre los grupos de bajo y alto uso de IA son diferentes)")
print(f"Media grupo 1 (Bajo uso IA): {media_1}")
print(f"Media grupo 3 (Alto uso IA): {media_3}")
print(f"Desviación estándar grupo 1: {std_1}")
print(f"Desviación estándar grupo 3: {std_3}")
print(f"t calculado = {t_stat:.4f}")
print(f"p (bilateral) = {p_value:.6f}")

# Mostrar los puntos críticos
print(f"Punto crítico superior: {t_critical_upper:.4f}")
print(f"Punto crítico inferior: {t_critical_lower:.4f}")

# Verificar si se rechaza H₀
if p_value < alpha:
    print(" Se rechaza H₀ → Las medias de tiempo de tarea entre los grupos de bajo y alto uso de IA son significativamente diferentes.")
else:
    print(" No se rechaza H₀ → No hay suficiente evidencia para decir que las medias son diferentes.")

