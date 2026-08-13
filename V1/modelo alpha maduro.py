import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# MODELO ALPHA MADURO: MASA EFECTIVA REGULARIZADA
# Exterior exacto Schwarzschild
# Núcleo tipo de Sitter
# Transición controlada por K/K_alpha
# =========================================================

# -----------------------------
# Constantes físicas
# -----------------------------
G = 6.67430e-11
c = 299792458.0
M_sun = 1.98847e30

# -----------------------------
# Parámetros del agujero negro
# -----------------------------
M = 10.0 * M_sun

# -----------------------------
# Parámetros del modelo alpha
# -----------------------------
k = 30.0       # controla K_alpha
Delta = 1.0    # ancho de la transición en x = K/K_alpha
xi = 1.0       # intensidad del núcleo regular

# -----------------------------
# Geometría base
# -----------------------------
def r_s(M: float) -> float:
    """Radio de Schwarzschild."""
    return 2.0 * G * M / c**2

RS = r_s(M)

def rho_of_r(M: float, r: float) -> float:
    """Densidad esférica media dentro de radio r."""
    return 3.0 * M / (4.0 * np.pi * r**3)

def K_sch(M: float, r: float) -> float:
    """Escalar de Kretschmann de Schwarzschild."""
    return 48.0 * G**2 * M**2 / (c**4 * r**6)

def K_alpha(M: float, k: float) -> float:
    """Umbral crítico de curvatura fijado por densidad en el horizonte."""
    rho_h = rho_of_r(M, r_s(M))
    rho_alpha = k * rho_h
    return (G**2 / c**4) * rho_alpha**2

KA = K_alpha(M, k)

def L_alpha(M: float, KA: float) -> float:
    """Longitud crítica asociada a K_alpha, definida por x=(L_alpha/r)^6."""
    return (48.0 * G**2 * M**2 / (c**4 * KA))**(1.0 / 6.0)

LA = L_alpha(M, KA)

# -----------------------------
# Variable de transición
# -----------------------------
def x_ratio(M: float, r: float, KA: float) -> float:
    """x = K_Sch / K_alpha."""
    return K_sch(M, r) / KA

# -----------------------------
# Smoothstep C^2
# -----------------------------
def smoothstep_c2(s: np.ndarray) -> np.ndarray:
    """
    Smoothstep quintica:
    0 -> 1 con continuidad hasta segunda derivada.
    """
    return 6.0 * s**5 - 15.0 * s**4 + 10.0 * s**3

def chi_transition(x: np.ndarray, Delta: float) -> np.ndarray:
    """
    Función de transición exacta:
    - 0 si x <= 1
    - 1 si x >= 1 + Delta
    - transición suave C^2 entre ambos
    """
    x = np.asarray(x, dtype=float)
    chi = np.zeros_like(x)

    mask_mid = (x > 1.0) & (x < 1.0 + Delta)
    s = (x[mask_mid] - 1.0) / Delta
    chi[mask_mid] = smoothstep_c2(s)

    mask_high = x >= (1.0 + Delta)
    chi[mask_high] = 1.0

    return chi

# -----------------------------
# Masa efectiva regularizada
# -----------------------------
def mu_alpha(M: float, r: np.ndarray, KA: float, Delta: float, xi: float) -> np.ndarray:
    """
    Perfil adimensional de masa efectiva.

    Propiedades:
    - mu -> 1 fuera (Schwarzschild exacto si x <= 1)
    - mu ~ xi * x^(-1/2) en el centro
    - x^(-1/2) ~ r^3, por tanto M_eff ~ r^3
    """
    x = x_ratio(M, r, KA)
    chi = chi_transition(x, Delta)

    # evitar problemas numéricos con r muy pequeños
    x_safe = np.maximum(x, 1e-300)

    return 1.0 - chi * (1.0 - xi * x_safe**(-0.5))

def M_eff(M: float, r: np.ndarray, KA: float, Delta: float, xi: float) -> np.ndarray:
    """Masa efectiva regularizada."""
    return M * mu_alpha(M, r, KA, Delta, xi)

def f_alpha(M: float, r: np.ndarray, KA: float, Delta: float, xi: float) -> np.ndarray:
    """Función métrica final."""
    return 1.0 - (2.0 * G * M_eff(M, r, KA, Delta, xi)) / (c**2 * r)

# -----------------------------
# Lambda efectiva del núcleo
# -----------------------------
def lambda_eff(M: float, LA: float, xi: float) -> float:
    """
    En el centro:
    f(r) ~ 1 - (Lambda_eff / 3) r^2
    """
    return 6.0 * G * M * xi / (c**2 * LA**3)

LAMBDA_EFF = lambda_eff(M, LA, xi)

# -----------------------------
# Test numérico
# -----------------------------
r_vals = np.logspace(np.log10(0.02 * RS), np.log10(20.0 * RS), 2000)
x_vals = x_ratio(M, r_vals, KA)
mu_vals = mu_alpha(M, r_vals, KA, Delta, xi)
Meff_vals = M_eff(M, r_vals, KA, Delta, xi)
f_vals = f_alpha(M, r_vals, KA, Delta, xi)

print("\n=== PARÁMETROS DEL MODELO ALPHA MADURO ===\n")
print(f"M                  = {M:.6e} kg")
print(f"r_s                = {RS:.6e} m")
print(f"K_alpha            = {KA:.6e}")
print(f"L_alpha            = {LA:.6e} m")
print(f"L_alpha / r_s      = {LA / RS:.6f}")
print(f"Delta              = {Delta:.6f}")
print(f"xi                 = {xi:.6f}")
print(f"Lambda_eff         = {LAMBDA_EFF:.6e}\n")

# puntos de control
test_factors = [20.0, 5.0, 2.0, 1.5, 1.1, 1.0, 0.9, 0.5, 0.1, 0.02]

print("=== TEST LOCAL ===\n")
for fac in test_factors:
    r = fac * RS
    x = x_ratio(M, r, KA)
    mu = mu_alpha(M, np.array([r]), KA, Delta, xi)[0]
    me = M_eff(M, np.array([r]), KA, Delta, xi)[0]
    ff = f_alpha(M, np.array([r]), KA, Delta, xi)[0]

    print(f"r = {fac:>5.2f} r_s | x = {x:>12.6e} | mu = {mu:>12.6e} | M_eff/M = {me/M:>12.6e} | f = {ff:>12.6e}")

# -----------------------------
# Comprobación asintótica central
# -----------------------------
r_small = np.array([0.02, 0.01, 0.005]) * RS
mu_small = mu_alpha(M, r_small, KA, Delta, xi)

print("\n=== TEST NÚCLEO ===\n")
for r, mu in zip(r_small, mu_small):
    # comparar con ley r^3
    approx = xi * (r / LA)**3
    print(f"r/RS = {r/RS:.5f} | mu = {mu:.6e} | xi*(r/L_alpha)^3 = {approx:.6e}")

# -----------------------------
# Gráficas
# -----------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# x = K/K_alpha
axes[0, 0].loglog(r_vals / RS, x_vals)
axes[0, 0].axhline(1.0, linestyle="--")
axes[0, 0].set_xlabel("r / r_s")
axes[0, 0].set_ylabel("K / K_alpha")
axes[0, 0].set_title("Variable de transición")

# mu_alpha
axes[0, 1].semilogx(r_vals / RS, mu_vals)
axes[0, 1].set_xlabel("r / r_s")
axes[0, 1].set_ylabel("mu_alpha")
axes[0, 1].set_title("Perfil adimensional de masa efectiva")

# M_eff / M
axes[1, 0].semilogx(r_vals / RS, Meff_vals / M)
axes[1, 0].set_xlabel("r / r_s")
axes[1, 0].set_ylabel("M_eff / M")
axes[1, 0].set_title("Masa efectiva normalizada")

# f_alpha
axes[1, 1].semilogx(r_vals / RS, f_vals, label="modelo alpha")
axes[1, 1].semilogx(r_vals / RS, 1.0 - RS / r_vals, linestyle="--", label="Schwarzschild")
axes[1, 1].set_xlabel("r / r_s")
axes[1, 1].set_ylabel("f(r)")
axes[1, 1].set_title("Función métrica")
axes[1, 1].legend()

plt.tight_layout()
plt.show()