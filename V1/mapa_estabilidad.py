import numpy as np
import matplotlib.pyplot as plt

# ============================================
# CONSTANTES FÍSICAS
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

def curvatura(M, r):
    return (G**2 * M**2) / (c**4 * r**6)

# ============================================
# K_ALPHA FÍSICO
# ============================================

def K_alpha(M, k_factor=5):
    r_s = radio_schwarzschild(M)
    rho_h = densidad(M, r_s)
    rho_alpha = k_factor * rho_h
    return (G**2 / c**4) * rho_alpha**2

# ============================================
# FUNCIÓN SIGMOIDE m(r)
# ============================================

def m(r, M, beta=8, k_factor=5):
    K = curvatura(M, r)
    Ka = K_alpha(M, k_factor)

    x = K / Ka
    z = beta * (x - 1)

    # evitar overflow numérico
    if z > 50:
        return 0.0
    elif z < -50:
        return 1.0
    else:
        return 1 / (1 + np.exp(z))

# ============================================
# MÉTRICA
# ============================================

def A(r, r_s):
    return 1 - r_s / r

# ============================================
# POTENCIAL EFECTIVO
# ============================================

def V_eff(r, M, beta=3, k_factor=5):
    r_s = radio_schwarzschild(M)
    return A(r, r_s) * m(r, M, beta, k_factor)

# ============================================
# DERIVADAS NUMÉRICAS
# ============================================

def dV_dr(r, M, h=1e-5):
    return (V_eff(r + h, M) - V_eff(r - h, M)) / (2 * h)

def d2V_dr2(r, M):
    h = r * 1e-5  # paso relativo
    return (V_eff(r + h, M) - 2 * V_eff(r, M) + V_eff(r - h, M)) / (h**2)

# ============================================
# CLASIFICACIÓN DE ESTABILIDAD
# ============================================

def clasificar(valor, tol=1e-9):
    if valor > tol:
        return "estable"
    elif valor < -tol:
        return "inestable"
    else:
        return "neutro"

# ============================================
# ANÁLISIS COMPLETO PARA UNA MASA
# ============================================

def analizar_masa(M, nombre):

    r_s = radio_schwarzschild(M)

    # rango: 1.2 r_s → 0.1 r_s
    factores = np.linspace(1.2, 0.2, 500)
    r_values = factores * r_s

    d2_values = []
    estados = []

    for r in r_values:
        val = d2V_dr2(r, M)
        d2_values.append(val)
        estados.append(clasificar(val))

    d2_values = np.array(d2_values)

    return factores, d2_values, estados

# ============================================
# MASAS
# ============================================

masas = [
    (10 * 1.989e30, "Pequeña"),
    (1e6 * 1.989e30, "Media"),
    (1e9 * 1.989e30, "Grande"),
]

# ============================================
# EJECUCIÓN + GRÁFICA
# ============================================

plt.figure(figsize=(10, 6))

for M, nombre in masas:
    factores, d2_values, estados = analizar_masa(M, nombre)

    plt.plot(factores, d2_values, label=nombre)

    # Detectar zonas estables
    estables = [f for f, s in zip(factores, estados) if s == "estable"]

    if estables:
        print(f"\n🔹 Masa {nombre}")
        print(f"Zona estable aprox: {min(estables):.3f} → {max(estables):.3f} r_s")
    else:
        print(f"\n🔹 Masa {nombre}")
        print("No hay zona estable")

# ============================================
# CONFIGURACIÓN GRÁFICA
# ============================================

plt.axhline(0)  # línea neutra
plt.xlabel("r / r_s")
plt.ylabel("d²V/dr²")
plt.title("Mapa de estabilidad del modelo α")
plt.legend()
plt.grid()

plt.gca().invert_xaxis()  # opcional: interior hacia la derecha

plt.show()