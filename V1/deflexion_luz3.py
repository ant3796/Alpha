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
# FUNCIONES FÍSICAS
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

# =========================
# MÉTRICA MODIFICADA (CLAVE)
# =========================
def A_mod(r, m_func):
    return (1 - r_s / r) * m_func(r)

# =========================
# ECUACIÓN CORRECTA (ACTUALIZADA)
# =========================
def trayectoria(m_func, b, phi_max=15):

    phi_vals = np.linspace(0, phi_max, 4000)
    r_vals = []

    r = b
    dphi = phi_vals[1] - phi_vals[0]

    for phi in phi_vals:

        A = A_mod(r, m_func)

        val = (r**4 / b**2) - r**2 * A

        if val <= 0:
            break

        dr = -np.sqrt(val)

        r = r + dr * dphi

        if r < r_s:
            break

        r_vals.append(r)

    phi_vals = phi_vals[:len(r_vals)]
    r_vals = np.array(r_vals)

    return phi_vals, r_vals

# =========================
# DEFLEXIÓN ROBUSTA
# =========================
def calcular_deflexion(phi_vals):
    return phi_vals[-1] - np.pi

# =========================
# BARRIDO DE IMPACTO
# =========================
b_values = [10, 5, 3, 2.7, 2.5, 2.3, 2.2, 2.1]

print("\n=== BARRIDO DE DEFLEXIÓN ===\n")

for factor in b_values:

    b = factor * r_s

    phi_a, r_a = trayectoria(m_alpha, b)
    phi_gr, r_gr = trayectoria(m_GR, b)

    if len(r_a) == 0 or len(r_gr) == 0:
        print(f"b = {factor:.2f} r_s → trayectoria no válida")
        continue

    delta_a = calcular_deflexion(phi_a)
    delta_gr = calcular_deflexion(phi_gr)

    print(f"\nb = {factor:.2f} r_s")
    print(f"  r_min α  = {np.min(r_a):.6e}")
    print(f"  r_min GR = {np.min(r_gr):.6e}")
    print(f"  def α  = {delta_a:.6e}")
    print(f"  def GR = {delta_gr:.6e}")
    print(f"  Δ      = {(delta_a - delta_gr):.6e}")

# =========================
# PLOT EJEMPLO (UNO SOLO)
# =========================
b = 2.3 * r_s

phi_a, r_a = trayectoria(m_alpha, b)
phi_gr, r_gr = trayectoria(m_GR, b)

x_a = r_a * np.cos(phi_a)
y_a = r_a * np.sin(phi_a)

x_gr = r_gr * np.cos(phi_gr)
y_gr = r_gr * np.sin(phi_gr)

plt.plot(x_a, y_a, label="Modelo α")
plt.plot(x_gr, y_gr, linestyle='--', label="GR")
plt.scatter(0, 0)

plt.legend()
plt.axis('equal')
plt.title("Comparación trayectorias (métrica modificada)")
plt.show()