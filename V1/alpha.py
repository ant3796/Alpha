import numpy as np

# ============================================
# CONSTANTES FÍSICAS
# ============================================

G = 6.67430e-11
c = 299792458

M = 1000000 * 1.989e30  # masa

# ============================================
# RADIO DE SCHWARZSCHILD
# ============================================

r_s = (2 * G * M) / c**2

# ============================================
# DENSIDAD
# ============================================

def volumen(r):
    return (4/3) * np.pi * r**3

def densidad(M, r):
    return M / volumen(r)

# ============================================
# DENSIDAD CRÍTICA (basada en horizonte)
# ============================================

rho_horizonte = densidad(M, r_s)

k_factor = 5  # 🔥 AJUSTABLE (clave del modelo)
rho_alpha = k_factor * rho_horizonte

# ============================================
# K_ALPHA (derivado físicamente)
# ============================================

#K_alpha = (G**2 / c**4) * rho_alpha**2
K_alpha = 1 / (r_s**4)
print(f"K_alpha físico: {K_alpha:.3e}")

# ============================================
# CURVATURA
# ============================================

def curvatura(r):
    return (G**2 * M**2) / (c**4 * r**6)

# ============================================
# MÉTRICA CON ESTADO ALPHA
# ============================================

def metrica_con_alpha(r):
    k = curvatura(r)

    if k >= K_alpha:
        return None

    val = 1 - r_s / r
    return val if val > 0 else None

# ============================================
# TEST
# ============================================

factores_test = [5, 2, 1.5, 1.1, 1.01, 1.001]

print("\n=== RESULTADOS ===")

for f in factores_test:
    r = f * r_s

    k = curvatura(r)
    m = metrica_con_alpha(r)

    print(f"\nr = {f:.3f} r_s")
    print(f"Curvatura: {k:.3e}")

    if m is None:
        print("Métrica: COLAPSO (Estado α)")
    else:
        print(f"Métrica: {m:.6f}")