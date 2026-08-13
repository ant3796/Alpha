import numpy as np
import matplotlib.pyplot as plt

# =========================
# CONSTANTES
# =========================
G = 6.67430e-11
c = 299792458

M = 5.972e30
beta = 8
k = 5

r_s = 2 * G * M / c**2

# =========================
# FUNCIONES
# =========================
def curvatura(r):
    return (G**2 * M**2) / (c**4 * r**6)

def K_alpha():
    rho_h = (3*M)/(4*np.pi*r_s**3)
    rho_alpha = k * rho_h
    return (G**2 / c**4) * rho_alpha**2

def m_alpha(r):
    K = curvatura(r)
    Ka = K_alpha()
    x = K / Ka
    return 1 / (1 + np.exp(beta * (x - 1)))

def m_GR(r):
    return 1.0

def A(r):
    return 1 - r_s / r

# =========================
# ECUACIÓN GENERAL
# =========================
def trayectoria(m_func, b, phi_max=10):

    phi_vals = np.linspace(0, phi_max, 2000)
    r_vals = []

    r = b

    for i in range(len(phi_vals)):
        phi = phi_vals[i]

        val = (r**4 / b**2) - r**2 * A(r) * m_func(r)

        if val < 0:
            break

        dr = -np.sqrt(val)

        dphi = phi_vals[1] - phi_vals[0]
        r = r + dr * dphi

        if r < r_s:
            break

        r_vals.append(r)

    phi_vals = phi_vals[:len(r_vals)]
    r_vals = np.array(r_vals)

    return phi_vals, r_vals

# =========================
# PARÁMETRO DE IMPACTO
# =========================
b = 2.3 * r_s
# =========================
# EJECUCIÓN
# =========================
phi_a, r_a = trayectoria(m_alpha, b)
phi_gr, r_gr = trayectoria(m_GR, b)

# =========================
# RESULTADOS
# =========================
print("\n=== RESULTADOS ===\n")

print("Modelo α:")
print(f"  r_min = {np.min(r_a):.6e}")

print("\nGR:")
print(f"  r_min = {np.min(r_gr):.6e}")

# =========================
# DEFLEXIÓN (aprox)
# =========================
def deflexion(phi_vals):
    return phi_vals[-1] - np.pi

delta_a = deflexion(phi_a)
delta_gr = deflexion(phi_gr)

print("\nDeflexión:")
print(f"  α  = {delta_a:.6e} rad")
print(f"  GR = {delta_gr:.6e} rad")
print(f"  Δ  = {delta_a - delta_gr:.6e} rad")

# =========================
# PLOT
# =========================
x_a = r_a * np.cos(phi_a)
y_a = r_a * np.sin(phi_a)

x_gr = r_gr * np.cos(phi_gr)
y_gr = r_gr * np.sin(phi_gr)

plt.plot(x_a, y_a, label="Modelo α")
plt.plot(x_gr, y_gr, linestyle='--', label="GR")
plt.scatter(0, 0)

plt.legend()
plt.axis('equal')
plt.title("Comparación trayectorias")
plt.show()