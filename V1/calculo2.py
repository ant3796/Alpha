import numpy as np

# ============================================
# CONSTANTES FÍSICAS
# ============================================

G = 6.67430e-11
c = 299792458
hbar = 1.054571817e-34  # 🔥 constante de Planck reducida

M = 1000000 * 1.989e30  # 1 millón de masas solares

# ============================================
# RADIO DE SCHWARZSCHILD
# ============================================

r_s = (2 * G * M) / c**2
print(f"\nRadio de Schwarzschild: {r_s:.2f} m\n")

# ============================================
# ESCALA DE PLANCK
# ============================================

l_p = np.sqrt((hbar * G) / (c**3))

# Curvatura de Planck (orden de magnitud)
K_alpha = 1 / (l_p**4)

print(f"Longitud de Planck: {l_p:.3e} m")
print(f"K_alpha (Planck): {K_alpha:.3e}\n")

# ============================================
# FUNCIONES
# ============================================

def tiempo_factor(r):
    val = 1 - r_s / r
    return np.sqrt(val) if val > 0 else None
 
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

print("=== RESULTADOS ===")

for f in factores_test:
    r = f * r_s

    t = tiempo_factor(r)
    k = curvatura(r)
    m = metrica_con_alpha(r)

    print(f"\nr = {f:.3f} r_s")
    print(f"Curvatura: {k:.3e}")

    if m is None:
        print("Métrica: COLAPSO (Estado α)")
        print("Tiempo: INDEFINIDO")
    else:
        print(f"Métrica: {m:.6f}")
        print(f"Tiempo: {t:.10f}")