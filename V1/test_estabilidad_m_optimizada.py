import numpy as np
import matplotlib.pyplot as plt

# ============================================
# CONSTANTES
# ============================================

G = 6.67430e-11
c = 299792458

M = 10 * 1.989e30
k = 5

# ============================================
# FUNCIONES BASE
# ============================================

def r_s(M):
    return (2 * G * M) / c**2

rs = r_s(M)

# ============================================
# CURVATURA (KRETSCHMANN)
# ============================================

def K(r):
    return (48 * G**2 * M**2) / (c**4 * r**6)

def K_alpha(k):
    rho_h = (3*M)/(4*np.pi*rs**3)
    return (G**2 / c**4) * (k * rho_h)**2

# ============================================
# NUEVA m(r) (OPTIMIZADA)
# ============================================

def m(r, beta):
    x = K(r) / K_alpha(k)
    return 0.5 * (1 - np.tanh(beta * (x - 1)))

# ============================================
# MÉTRICA Y POTENCIAL
# ============================================

def A(r):
    return 1 - rs / r

def V_eff(r, beta):
    return A(r) * m(r, beta)

# ============================================
# DERIVADAS NUMÉRICAS
# ============================================

def dV(r, beta, h):
    return (V_eff(r+h, beta) - V_eff(r-h, beta)) / (2*h)

def d2V(r, beta, h):
    return (V_eff(r+h, beta) - 2*V_eff(r, beta) + V_eff(r-h, beta)) / (h**2)

# ============================================
# PARÁMETROS DE TEST
# ============================================

betas = [1, 3, 5, 10, 15, 20]
r_vals = np.linspace(1.2*rs, 0.5*rs, 1000)

# ============================================
# ANÁLISIS
# ============================================

print("\n=== TEST DE ESTABILIDAD (m optimizada) ===\n")

for beta in betas:

    print(f"\n--- beta = {beta} ---")

    V = []
    dV_vals = []
    d2V_vals = []

    for r in r_vals:

        h = r * 1e-5

        V.append(V_eff(r, beta))
        dV_vals.append(dV(r, beta, h))
        d2V_vals.append(d2V(r, beta, h))

    V = np.array(V)
    dV_vals = np.array(dV_vals)
    d2V_vals = np.array(d2V_vals)

    # ========================================
    # BUSCAR PUNTOS CRÍTICOS
    # ========================================

    puntos = []

    for i in range(len(r_vals)-1):
        if dV_vals[i] * dV_vals[i+1] < 0:
            r_crit = (r_vals[i] + r_vals[i+1]) / 2
            puntos.append(r_crit)

    if len(puntos) == 0:
        print("No hay puntos críticos ❌")
    else:
        print(f"Puntos críticos encontrados: {len(puntos)}")

        for r_crit in puntos:

            h = r_crit * 1e-5
            estabilidad = d2V(r_crit, beta, h)

            if estabilidad > 0:
                estado = "ESTABLE ✅"
            elif estabilidad < 0:
                estado = "INESTABLE ❌"
            else:
                estado = "NEUTRO ⚠️"

            print(f"r_crit / r_s = {r_crit/rs:.6f} → {estado}")

    # ========================================
    # PLOT
    # ========================================

    plt.figure(figsize=(8,5))
    plt.plot(r_vals/rs, V, label="V_eff")
    plt.axvline(1.0, linestyle='--', label="Horizonte")

    plt.title(f"Potencial efectivo (beta={beta})")
    plt.xlabel("r / r_s")
    plt.ylabel("V_eff")

    plt.legend()
    plt.grid()

    plt.show()

# ============================================
# FIN
# ============================================

print("\n=== FIN DEL TEST ===\n")