import numpy as np
import matplotlib.pyplot as plt

G = 6.67430e-11
c = 299792458

M = 10 * 1.989e30
k = 5

def r_s(M):
    return (2 * G * M) / c**2

rs = r_s(M)

def K(r):
    return (48 * G**2 * M**2) / (c**4 * r**6)

def K_alpha(k):
    rho_h = (3*M)/(4*np.pi*rs**3)
    return (G**2 / c**4) * (k * rho_h)**2

def m(r, beta, k):
    x = K(r) / K_alpha(k)
    return 0.5 * (1 - np.tanh(beta * (x - 1)))

def A(r):
    return 1 - rs / r

def f(r, beta, k):
    return A(r) * m(r, beta, k)

def df(r, beta, k, h):
    return (f(r+h,beta,k) - f(r-h,beta,k)) / (2*h)

def d2f(r, beta, k, h):
    return (f(r+h,beta,k) - 2*f(r,beta,k) + f(r-h,beta,k)) / (h**2)

# GRID
betas = np.linspace(1, 20, 120)
r_vals = np.linspace(0.5*rs, 1.2*rs, 300)

Z = np.zeros((len(betas), len(r_vals)))

# CÁLCULO
for i, beta in enumerate(betas):
    for j, r in enumerate(r_vals):

        h = r * 1e-5

        rho_val = abs(df(r, beta, k, h))
        pt = d2f(r, beta, k, h)

        Z[i, j] = rho_val - abs(pt)

# ============================================
# 🔥 DEBUG NUMÉRICO
# ============================================

print("\n=== ESTADÍSTICAS DEC ===\n")
print(f"Z min: {np.min(Z):.6e}")
print(f"Z max: {np.max(Z):.6e}")
print(f"Z mean: {np.mean(Z):.6e}")
print(f"Z std: {np.std(Z):.6e}")

# punto más positivo
idx_max = np.unravel_index(np.argmax(Z), Z.shape)
print("\nMáximo en:")
print(f"beta = {betas[idx_max[0]]:.3f}")
print(f"r/r_s = {(r_vals[idx_max[1]]/rs):.3f}")

# punto más negativo
idx_min = np.unravel_index(np.argmin(Z), Z.shape)
print("\nMínimo en:")
print(f"beta = {betas[idx_min[0]]:.3f}")
print(f"r/r_s = {(r_vals[idx_min[1]]/rs):.3f}")

# ============================================
# PLOT SIN NORMALIZAR (CLAVE)
# ============================================

plt.figure(figsize=(10,6))

im = plt.imshow(
    Z,
    extent=[0.5, 1.2, 1, 20],
    aspect='auto'
)

plt.xlabel("r / r_s")
plt.ylabel("beta")

plt.title("Mapa DEC REAL (SIN NORMALIZAR)")

cbar = plt.colorbar(im)
cbar.set_label("ρ - |p_t| (valor real)")

plt.axvline(1.0, linestyle='--')

plt.show()