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
# K_ALPHA
# =========================
def K_alpha():
    return curvatura(1.01 * r_s)

# =========================
# SIGMOIDE
# =========================
def metrica_sigmoide(r):
    K = curvatura(r)
    Ka = K_alpha()
    x = K / Ka
    return 1 / (1 + np.exp(beta * (x - 1)))

# =========================
# DERIVADA DE m
# =========================
def dm_dr(r):
    K = curvatura(r)
    Ka = K_alpha()
    m = metrica_sigmoide(r)

    dK = dK_dr(r)

    return -beta * m * (1 - m) * (dK / Ka)

# =========================
# A(r)
# =========================
def A(r):
    return 1 - r_s / r

def dA_dr(r):
    return r_s / r**2

# =========================
# NEC (proporcional)
# =========================
def NEC(r):
    m = metrica_sigmoide(r)
    return -(dA_dr(r) * m + A(r) * dm_dr(r))

# =========================
# MÉTRICA MODIFICADA
# =========================
def g_tt(r):
    return -(A(r) * metrica_sigmoide(r))

def g_rr(r):
    return 1 / (A(r) * metrica_sigmoide(r))

# =========================
# BARRIDO
# =========================
print("\n=== MÉTRICA + NEC ===\n")

for factor in [5, 2, 1.5, 1.2, 1.1, 1.05, 1.02, 1.01]:
    r = factor * r_s

    m = metrica_sigmoide(r)
    nec = NEC(r)

    print(f"r = {factor:.3f} r_s | m = {m:.6f} | NEC ~ {nec:.6e}")