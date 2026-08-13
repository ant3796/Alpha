import numpy as np

# =========================
# CONSTANTES
# =========================
G = 6.67430e-11
c = 299792458

M = 5.972e30
beta = 3
k = 5

r_s = 2 * G * M / c**2

# =========================
# FUNCIONES BASE
# =========================
def curvatura(r):
    return (G**2 * M**2) / (c**4 * r**6)

def dK_dr(r):
    K = curvatura(r)
    return -6 * K / r

def densidad(r):
    return (3 * M) / (4 * np.pi * r**3)

def K_alpha():
    rho_h = densidad(r_s)
    rho_alpha = k * rho_h
    return (G**2 / c**4) * rho_alpha**2

# =========================
# SIGMOIDE
# =========================
def m(r):
    K = curvatura(r)
    Ka = K_alpha()
    x = K / Ka

    z = beta * (x - 1)

    if z > 50:
        return 0.0
    elif z < -50:
        return 1.0
    else:
        return 0.5 * (1 - np.tanh(z))

def dm_dr(r):
    K = curvatura(r)
    Ka = K_alpha()
    val = m(r)
    dK = dK_dr(r)

    return -beta * val * (1 - val) * (dK / Ka)

# derivada segunda (numérica estable)
def d2m_dr2(r, h=1e-4):
    return (m(r+h) - 2*m(r) + m(r-h)) / (h**2)

# =========================
# MÉTRICA
# =========================
def A(r):
    return 1 - r_s / r

def dA_dr(r):
    return r_s / r**2

def d2A_dr2(r):
    return -2 * r_s / r**3

# =========================
# f(r) = A * m
# =========================
def f(r):
    return A(r) * m(r)

def df_dr(r):
    return dA_dr(r) * m(r) + A(r) * dm_dr(r)

def d2f_dr2(r):
    return (
        d2A_dr2(r) * m(r)
        + 2 * dA_dr(r) * dm_dr(r)
        + A(r) * d2m_dr2(r)
    )

# =========================
# TENSOR REAL
# =========================
def rho(r):
    return (1 / (8 * np.pi * G)) * (1 - f(r) - r * df_dr(r)) / (r**2)

def p_r(r):
    return (1 / (8 * np.pi * G)) * (f(r) - 1 + r * df_dr(r)) / (r**2)

def p_t(r):
    return (1 / (8 * np.pi * G)) * (d2f_dr2(r) / 2)

# =========================
# CONDICIONES DE ENERGÍA
# =========================
def NEC(r):
    return rho(r) + p_r(r)

def WEC(r):
    return rho(r), rho(r) + p_r(r)

def DEC(r):
    return rho(r) - abs(p_r(r)), rho(r) - abs(p_t(r))

# =========================
# BARRIDO
# =========================
print("\n=== ENERGY CONDITIONS (REAL) ===\n")

factores = np.linspace(1.2, 0.5, 50)

for fct in factores:
    r = fct * r_s

    nec = NEC(r)
    wec_rho, wec_nec = WEC(r)
    dec_r, dec_t = DEC(r)

    print(f"r = {fct:.3f} r_s")
    print(f"  NEC: {nec:.3e}")
    print(f"  WEC: rho={wec_rho:.3e}, rho+p={wec_nec:.3e}")
    print(f"  DEC: rho-|pr|={dec_r:.3e}, rho-|pt|={dec_t:.3e}")
    print("")