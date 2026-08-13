import numpy as np

# ============================================
# CONSTANTES
# ============================================

G = 6.67430e-11
c = 299792458
M = 10 * 1.989e30

# ============================================
# RADIO DE SCHWARZSCHILD
# ============================================

def radio_schwarzschild(M):
    return (2 * G * M) / (c**2)

r_s = radio_schwarzschild(M)

# ============================================
# CURVATURA
# ============================================

def curvatura(r):
    return (G**2 * M**2) / (c**4 * r**6)

# ============================================
# K_ALPHA (tu valor actual)
# ============================================

K_alpha = 4.677e-39

# ============================================
# DATOS
# ============================================

factores = np.array([
    5, 2, 1.5, 1.2, 1.1, 1.05,
    1.02, 1.01, 1.005, 1.001,
    1.0005, 1.0001
])

r_values = factores * r_s
K_values = np.array([curvatura(r) for r in r_values])
ratios = K_values / K_alpha

# ============================================
# DERIVADA NUMÉRICA (pendiente real)
# ============================================

derivadas = []

for i in range(1, len(K_values)):
    dK = K_values[i] - K_values[i-1]
    dr = r_values[i] - r_values[i-1]
    derivadas.append(dK / dr)

derivadas = np.array(derivadas)

# ============================================
# RESULTADOS
# ============================================

print("\n=== CURVATURA Y RATIO ===")

for i in range(len(r_values)):
    print(f"\nr = {factores[i]:.6f} r_s")
    print(f"K = {K_values[i]:.3e}")
    print(f"K/K_alpha = {ratios[i]:.6f}")

print("\n=== PENDIENTE (dK/dr) ===")

for i in range(len(derivadas)):
    print(f"\nEntre {factores[i]:.6f} → {factores[i+1]:.6f} r_s")
    print(f"dK/dr = {derivadas[i]:.3e}")

# ============================================
# DETECCIÓN DE ZONA CRÍTICA
# ============================================

max_slope_index = np.argmax(np.abs(derivadas))

print("\n=== ZONA CRÍTICA ===")
print(f"Máxima pendiente entre:")
print(f"{factores[max_slope_index]:.6f} → {factores[max_slope_index+1]:.6f} r_s")