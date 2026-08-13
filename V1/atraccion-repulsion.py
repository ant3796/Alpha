import numpy as np

# ============================================
# CONSTANTES
# ============================================

G = 6.67430e-11
c = 299792458

M = 5.972e30
beta = 8
k = 5  # puedes cambiarlo

# ============================================
# RADIO SCHWARZSCHILD
# ============================================

r_s = 2 * G * M / c**2

# ============================================
# FUNCIONES FÍSICAS
# ============================================

def volumen(r):
    return (4/3) * np.pi * r**3

def densidad(r):
    return (3 * M) / (4 * np.pi * r**3)

def curvatura(r):
    return (G**2 * M**2) / (c**4 * r**6)

# ============================================
# K_ALPHA FÍSICO (IMPORTANTE)
# ============================================

def K_alpha():
    rho_h = densidad(r_s)
    rho_alpha = k * rho_h
    return (G**2 / c**4) * rho_alpha**2

# ============================================
# SIGMOIDE
# ============================================

def m(r):
    K = curvatura(r)
    Ka = K_alpha()
    x = K / Ka

    z = beta * (x - 1)

    # evitar overflow
    if z > 50:
        return 0.0
    elif z < -50:
        return 1.0
    else:
        return 1 / (1 + np.exp(z))

# ============================================
# MÉTRICA
# ============================================

def A(r):
    return 1 - r_s / r

def g_tt(r):
    return -(A(r) * m(r))

# ============================================
# POTENCIAL EFECTIVO (forma simple)
# ============================================

def V_eff(r):
    # puedes modificar esta forma según tu modelo exacto
    return A(r) * m(r)

# ============================================
# DERIVADA NUMÉRICA
# ============================================

def dV_dr(r, h=1e-6):
    return (V_eff(r + h) - V_eff(r - h)) / (2 * h)

# ============================================
# BÚSQUEDA DE RAÍZ (bisección)
# ============================================

def encontrar_punto_critico(r_min, r_max, tol=1e-9, max_iter=100):

    a = r_min
    b = r_max

    if dV_dr(a) * dV_dr(b) > 0:
        return None  # no hay cambio de signo

    for _ in range(max_iter):
        mid = (a + b) / 2
        val = dV_dr(mid)

        if abs(val) < tol:
            return mid

        if dV_dr(a) * val < 0:
            b = mid
        else:
            a = mid

    return (a + b) / 2



# ============================================
# EJECUCIÓN
# ============================================

print("\n=== BÚSQUEDA DE r CRÍTICO ===\n")

r_crit = encontrar_punto_critico(0.8 * r_s, 1.2 * r_s)


def d2V_dr2(r, h=1e-5):
    return (V_eff(r + h) - 2*V_eff(r) + V_eff(r - h)) / (h**2)

print("\n=== ESTABILIDAD ===")
print(f"d2V/dr2 = {d2V_dr2(r_crit):.6e}")


if r_crit:
    print(f"r_crit = {r_crit:.6e} m")
    print(f"r_crit / r_s = {r_crit / r_s:.6f}")

    print("\nVerificación:")
    print(f"dV/dr ≈ {dV_dr(r_crit):.6e}")
else:
    print("No se encontró punto crítico en el rango")

    


    