import numpy as np

# ============================================
# CONSTANTES
# ============================================

G = 6.67430e-11
c = 299792458

# ============================================
# FUNCIONES BASE
# ============================================

def radio_schwarzschild(M):
    return (2 * G * M) / c**2

def volumen(r):
    return (4/3) * np.pi * r**3

def densidad(M, r):
    return M / volumen(r)

def kretschmann(M, r):
    return (48 * G**2 * M**2) / (c**4 * r**6)

def K_alpha(M, r_s, k):
    rho_h = densidad(M, r_s)
    rho_alpha = k * rho_h
    return (G**2 / c**4) * rho_alpha**2

# ============================================
# NUEVAS FUNCIONES m(r)
# ============================================

# 🔴 OPCIÓN 1 — exponencial (MUY SUAVE)
def m_exp(M, r, r_s, beta=2, k=5, n=2):
    K = kretschmann(M, r)
    Ka = K_alpha(M, r_s, k)

    x = K / Ka
    return np.exp(-(x**n))


# 🔵 OPCIÓN 2 — racional (CONTROLABLE)
def m_racional(M, r, r_s, beta=2, k=5, n=3):
    K = kretschmann(M, r)
    Ka = K_alpha(M, r_s, k)

    x = K / Ka
    return 1 / (1 + x**n)


# 🟢 OPCIÓN 3 — tanh (recomendada final)
def m_tanh(M, r, r_s, beta=5, k=5):
    K = kretschmann(M, r)
    Ka = K_alpha(M, r_s, k)

    x = K / Ka
    z = beta * (x - 1)

    return 0.5 * (1 - np.tanh(z))


# ============================================
# MÉTRICA
# ============================================

def A(r, r_s):
    return 1 - r_s / r

def V_eff(M, r, r_s, tipo="tanh"):
    if tipo == "exp":
        m_val = m_exp(M, r, r_s)
    elif tipo == "racional":
        m_val = m_racional(M, r, r_s)
    else:
        m_val = m_tanh(M, r, r_s)

    return A(r, r_s) * m_val