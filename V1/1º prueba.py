import numpy as np

# ============================================
# CONSTANTES
# ============================================
G = 6.67430e-11
c = 299792458
beta = 8
k = 5  # mantenemos fijo para esta prueba

# ============================================
# FUNCIONES BASE
# ============================================

def radio_schwarzschild(M):
    return (2 * G * M) / c**2

def volumen(r):
    return (4/3) * np.pi * r**3

def densidad(M, r):
    return M / volumen(r)

def curvatura(M, r):
    return (G**2 * M**2) / (c**4 * r**6)

def K_alpha(M, r_s):
    rho_h = densidad(M, r_s)
    rho_alpha = k * rho_h
    return (G**2 / c**4) * rho_alpha**2

# ============================================
# SIGMOIDE
# ============================================

def m(M, r, r_s):
    K = curvatura(M, r)
    Ka = K_alpha(M, r_s)
    x = K / Ka

    z = beta * (x - 1)

    if z > 50:
        return 0.0
    elif z < -50:
        return 1.0
    else:
        return 1 / (1 + np.exp(z))

# ============================================
# MÉTRICA Y POTENCIAL
# ============================================

def A(r, r_s):
    return 1 - r_s / r

def V_eff(M, r, r_s):
    return A(r, r_s) * m(M, r, r_s)

# ============================================
# DERIVADAS NUMÉRICAS
# ============================================

def dV_dr(M, r, r_s, h=1e-6):
    return (V_eff(M, r+h, r_s) - V_eff(M, r-h, r_s)) / (2*h)

def d2V_dr2(M, r, r_s, h=1e-5):
    return (V_eff(M, r+h, r_s) - 2*V_eff(M, r, r_s) + V_eff(M, r-h, r_s)) / (h**2)

# ============================================
# BUSCAR PUNTO CRÍTICO
# ============================================

def encontrar_punto_critico(M, r_s):

    r_vals = np.linspace(1.2*r_s, 0.7*r_s, 2000)

    for i in range(len(r_vals)-1):
        r1 = r_vals[i]
        r2 = r_vals[i+1]

        if dV_dr(M, r1, r_s) * dV_dr(M, r2, r_s) < 0:
            return (r1 + r2) / 2

    return None

# ============================================
# TEST MASAS
# ============================================

masas = [
    10 * 1.989e30,       # estrella
    1e6 * 1.989e30,      # SMBH pequeño
    1e9 * 1.989e30       # SMBH gigante
]

print("\n=== PRUEBA 1: INVARIANZA DE ESCALA ===\n")

for M in masas:

    r_s = radio_schwarzschild(M)

    r_crit = encontrar_punto_critico(M, r_s)

    print("\n-----------------------------------")
    print(f"Masa: {M:.3e} kg")
    print(f"r_s: {r_s:.3e} m")

    if r_crit:
        ratio = r_crit / r_s
        estabilidad = d2V_dr2(M, r_crit, r_s)

        print(f"r_crit: {r_crit:.3e} m")
        print(f"r_crit / r_s: {ratio:.6f}")
        print(f"d2V/dr2: {estabilidad:.3e}")

        if estabilidad > 0:
            print("→ MÍNIMO ESTABLE")
        else:
            print("→ INESTABLE")

    else:
        print("No se encontró punto crítico")

    # =========================
    # INTERIOR PROFUNDO
    # =========================

    print("\nInterior profundo:")

    for f in [0.5, 0.3, 0.1]:
        r = f * r_s

        V = V_eff(M, r, r_s)
        print(f"r = {f:.2f} r_s → V_eff = {V:.3e}")