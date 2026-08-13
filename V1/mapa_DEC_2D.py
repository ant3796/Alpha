import numpy as np
import matplotlib.pyplot as plt

# ============================================
# CONSTANTES
# ============================================

G = 6.67430e-11
c = 299792458

M = 10 * 1.989e30
k = 5  # 🔥 importante: definido global

# ============================================
# FUNCIONES BASE
# ============================================

def r_s(M):
    return (2 * G * M) / c**2

rs = r_s(M)

# ============================================
# CURVATURA
# ============================================

def K(r):
    return (48 * G**2 * M**2) / (c**4 * r**6)

def K_alpha(k):
    rho_h = (3*M)/(4*np.pi*rs**3)
    return (G**2 / c**4) * (k * rho_h)**2

# ============================================
# MODELO m(r)
# ============================================

def m(r, beta, k):
    x = K(r) / K_alpha(k)
    return 0.5 * (1 - np.tanh(beta * (x - 1)))

# ============================================
# MÉTRICA
# ============================================

def A(r):
    return 1 - rs / r

def f(r, beta, k):
    return A(r) * m(r, beta, k)

# ============================================
# DERIVADAS NUMÉRICAS
# ============================================

def df(r, beta, k, h):
    return (f(r+h,beta,k) - f(r-h,beta,k)) / (2*h)

def d2f(r, beta, k, h):
    return (f(r+h,beta,k) - 2*f(r,beta,k) + f(r-h,beta,k)) / (h**2)

# ============================================
# GRID
# ============================================

betas = np.linspace(1, 20, 120)
r_vals = np.linspace(0.5*rs, 1.2*rs, 300)

Z = np.zeros((len(betas), len(r_vals)))

# ============================================
# CÁLCULO DEC
# ============================================

for i, beta in enumerate(betas):
    for j, r in enumerate(r_vals):

        h = r * 1e-5

        rho_val = abs(df(r, beta, k, h))     # densidad efectiva
        pt = d2f(r, beta, k, h)              # presión tangencial

        Z[i, j] = rho_val - abs(pt)

# ============================================
# NORMALIZACIÓN (CLAVE)
# ============================================

Z_max = np.max(np.abs(Z))

if Z_max != 0:
    Z = Z / Z_max

# ============================================
# PLOT MEJORADO
# ============================================

plt.figure(figsize=(10,6))

im = plt.imshow(
    Z,
    extent=[0.5, 1.2, 1, 20],
    aspect='auto'
)

plt.xlabel("r / r_s")
plt.ylabel("beta")

plt.title("Mapa DEC REAL (ρ - |p_t|)")

cbar = plt.colorbar(im)
cbar.set_label("DEC normalizado")

# 🔥 Línea horizonte (referencia física)
plt.axvline(1.0, linestyle='--')

plt.show()