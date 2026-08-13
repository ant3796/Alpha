import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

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

def m(r):
    K = curvatura(r)
    Ka = K_alpha()
    x = K / Ka
    return 1 / (1 + np.exp(beta * (x - 1)))

def A(r):
    return 1 - r_s / r

# =========================
# ECUACIÓN CORRECTA
# =========================
def dr_dphi(phi, r):
    val = (r**4 / b**2) - r**2 * A(r) * m(r)
    
    if val < 0:
        return 0  # evita raíces complejas
    
    return -np.sqrt(val)

# =========================
# PARÁMETRO DE IMPACTO
# =========================
b = 10 * r_s

# =========================
# INTEGRACIÓN
# =========================
phi_vals = np.linspace(0, 10, 1000)
r_vals = []

r = b  # condición inicial razonable

for phi in phi_vals:
    dr = dr_dphi(phi, r)
    r = r + dr * (phi_vals[1] - phi_vals[0])
    
    if r < r_s:
        break
    
    r_vals.append(r)

phi_vals = phi_vals[:len(r_vals)]

# =========================
# RESULTADOS
# =========================
r_vals = np.array(r_vals)

x = r_vals * np.cos(phi_vals)
y = r_vals * np.sin(phi_vals)

print("\n=== RESULTADOS CORREGIDOS ===\n")
print(f"r mínimo = {np.min(r_vals):.3e} m")

plt.plot(x, y)
plt.scatter(0, 0)
plt.axis('equal')
plt.title("Trayectoria luz (modelo α corregido)")
plt.show()