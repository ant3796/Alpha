import numpy as np

# =========================
# CONSTANTES
# =========================
G = 6.67430e-11
c = 299792458

M = 5.972e30
beta = 8

# =========================
# RADIO SCHWARZSCHILD
# =========================
r_s = 2 * G * M / c**2

# =========================
# CURVATURA
# =========================
def curvatura(r):
    return (G**2 * M**2) / (c**4 * r**6)

def dK_dr(r):
    K = curvatura(r)
    return -6 * K / r

# =========================
# K_ALPHA (como lo tienes ahora)
# =========================
def K_alpha():
    return curvatura(1.01 * r_s)

# =========================
# SIGMOIDE m(r)
# =========================
def m(r):
    K = curvatura(r)
    Ka = K_alpha()
    x = K / Ka
    return 1 / (1 + np.exp(beta * (x - 1)))

def dm_dr(r):
    K = curvatura(r)
    Ka = K_alpha()
    val = m(r)
    dK = dK_dr(r)
    return -beta * val * (1 - val) * (dK / Ka)

# =========================
# A(r)
# =========================
def A(r):
    return 1 - r_s / r

def dA_dr(r):
    return r_s / r**2

# =========================
# POTENCIAL EFECTIVO
# =========================
def V_eff(r):
    return A(r) * m(r)

def dV_dr(r):
    return dA_dr(r) * m(r) + A(r) * dm_dr(r)

# =========================
# DINÁMICA
# =========================
def dr_dtau(r, E):
    val = E**2 - V_eff(r)
    if val < 0:
        return 0
    return np.sqrt(val)

def d2r_dtau2(r):
    return -0.5 * dV_dr(r)

# =========================
# SIMULACIÓN NUMÉRICA
# =========================
print("\n=== DINÁMICA RADIAL ===\n")

E = 1.0  # energía (partícula cayendo desde el infinito)

radios = [5, 2, 1.5, 1.2, 1.1, 1.05, 1.02, 1.01, 1.005]

for f in radios:
    r = f * r_s

    v = dr_dtau(r, E)
    a = d2r_dtau2(r)
    pot = V_eff(r)

    print(f"r = {f:.3f} r_s")
    print(f"  V_eff = {pot:.6e}")
    print(f"  dr/dτ = {v:.6e}")
    print(f"  d²r/dτ² = {a:.6e}")
    print("")