import numpy as np
import matplotlib.pyplot as plt

# =========================
# CONSTANTES
# =========================
G = 6.67430e-11
c = 299792458

M = 5.972e30
beta = 1
k = 10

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
# MÉTRICA
# =========================
def A_mod(r, m_func):
    return (1 - r_s / r) * m_func(r)

# =========================
# TRAYECTORIA
# =========================
def trayectoria(m_func, b, phi_max=20):

    phi_vals = np.linspace(0, phi_max, 5000)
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
# DEFLEXIÓN
# =========================
def deflexion(phi_vals):
    return phi_vals[-1] - np.pi

# =========================
# BARRIDO FINO
# =========================
b_factors = np.linspace(2.2, 3.0, 50)

delta_alpha = []
delta_gr = []
delta_diff = []
b_real = []

print("\n=== BARRIDO FINO ===\n")

for f in b_factors:

    b = f * r_s

    phi_a, r_a = trayectoria(m_alpha, b)
    phi_gr, r_gr = trayectoria(m_GR, b)

    if len(phi_a) < 10 or len(phi_gr) < 10:
        continue

    d_a = deflexion(phi_a)
    d_gr = deflexion(phi_gr)

    delta_alpha.append(d_a)
    delta_gr.append(d_gr)
    delta_diff.append(d_a - d_gr)
    b_real.append(f)

    print(f"b = {f:.3f} r_s | Δα = {d_a:.6e} | ΔGR = {d_gr:.6e} | diff = {(d_a - d_gr):.6e}")

# =========================
# ARRAYS
# =========================
b_real = np.array(b_real)
delta_alpha = np.array(delta_alpha)
delta_gr = np.array(delta_gr)
delta_diff = np.array(delta_diff)

# =========================
# DETECCIÓN PHOTON SPHERE
# =========================
# buscamos donde la deflexión crece bruscamente (diverge)

threshold = 5  # radianes (heurístico)

photon_alpha = None
photon_gr = None

for i in range(len(delta_alpha)):
    if abs(delta_alpha[i]) > threshold:
        photon_alpha = b_real[i]
        break

for i in range(len(delta_gr)):
    if abs(delta_gr[i]) > threshold:
        photon_gr = b_real[i]
        break

print("\n=== PHOTON SPHERE APROX ===\n")

print(f"GR (esperado ≈ 2.6 r_s): {photon_gr}")
print(f"Modelo α: {photon_alpha}")

# =========================
# GRÁFICAS
# =========================
plt.figure()
plt.plot(b_real, delta_alpha, label="Deflexión α")
plt.plot(b_real, delta_gr, '--', label="Deflexión GR")
plt.xlabel("b / r_s")
plt.ylabel("Deflexión (rad)")
plt.title("Deflexión vs parámetro de impacto")
plt.legend()
plt.grid()

plt.figure()
plt.plot(b_real, delta_diff)
plt.xlabel("b / r_s")
plt.ylabel("Δα - ΔGR")
plt.title("Diferencia de deflexión (α - GR)")
plt.grid()

plt.show()