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

def volumen_elemento(r):
    return 4 * np.pi * r**2

# ============================================
# MODELO (usa tu m_tanh)
# ============================================

def m(r, M, r_s, beta=5, k=5):
    K = (48 * G**2 * M**2) / (c**4 * r**6)
    rho_h = (3*M)/(4*np.pi*r_s**3)
    Ka = (G**2 / c**4) * (k * rho_h)**2

    x = K / Ka
    return 0.5 * (1 - np.tanh(beta * (x - 1)))

def A(r, r_s):
    return 1 - r_s / r

# ============================================
# DERIVADAS
# ============================================

def derivada(f, r, h=1e-6):
    return (f(r+h) - f(r-h)) / (2*h)

def derivada2(f, r, h=1e-5):
    return (f(r+h) - 2*f(r) + f(r-h)) / (h**2)

# ============================================
# TENSOR EFECTIVO
# ============================================

def rho(M, r, r_s):
    f = lambda x: A(x, r_s) * m(x, M, r_s)
    return abs(derivada(f, r))

def pt(M, r, r_s):
    f = lambda x: A(x, r_s) * m(x, M, r_s)
    return derivada2(f, r)

# ============================================
# INTEGRAL
# ============================================

def energia_exotica_total(M):

    r_s = radio_schwarzschild(M)

    r_vals = np.linspace(0.5*r_s, 1.2*r_s, 500)

    total = 0

    for r in r_vals:
        val = rho(M, r, r_s) - abs(pt(M, r, r_s))
        dV = volumen_elemento(r) * (r_vals[1] - r_vals[0])

        if val < 0:
            total += val * dV

    return total

# ============================================
# TEST
# ============================================

M = 10 * 1.989e30

E = energia_exotica_total(M)

print("\n=== ENERGÍA EXÓTICA TOTAL ===\n")
print(f"E_exótica = {E:.6e}")