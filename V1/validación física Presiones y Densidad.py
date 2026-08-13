import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# MODELO ALPHA - FORMULACIÓN MADURA CON MASA EFECTIVA
# Unidades geometrizadas: G = c = 1
# ============================================================

# ------------------------------------------------------------
# PARÁMETROS FÍSICOS DEL MODELO
# ------------------------------------------------------------
M = 1.0                  # Masa ADM total
r_s = 2.0 * M            # Radio de Schwarzschild
beta = 3.0               # Brusquedad de la transición sigmoide
k = 1.0                  # Parámetro adimensional del paper: rho_alpha = k * rho(r_s)
r0 = 0.35 * r_s          # Escala del núcleo regular (ajustable, pero física)

# ------------------------------------------------------------
# GRID RADIAL
# ------------------------------------------------------------
r_min = 1e-3 * r_s
r_max = 3.0 * r_s
n_points = 4000
r = np.linspace(r_min, r_max, n_points)
dr = r[1] - r[0]

# ============================================================
# FUNCIONES BASE
# ============================================================

def kretschmann_schwarzschild(r_vals: np.ndarray) -> np.ndarray:
    """
    Escalar de Kretschmann para Schwarzschild en unidades G=c=1:
        K = 48 M^2 / r^6
    """
    return 48.0 * M**2 / (r_vals**6)

def densidad_horizonte() -> float:
    """
    Densidad efectiva en r_s:
        rho(r_s) = 3 M / (4 pi r_s^3)
    """
    return 3.0 * M / (4.0 * np.pi * r_s**3)

def K_alpha_from_k(k_value):
    rho_h = densidad_horizonte()
    rho_alpha = k_value * rho_h
    A = 1e6  # <-- AJUSTA ESTO
    return (rho_alpha**2) * A
    """
    Escala crítica coherente con el paper:
        K_alpha = rho_alpha^2
    en unidades G=c=1, donde
        rho_alpha = k * rho(r_s)
    """
    rho_h = densidad_horizonte()
    rho_alpha = k_value * rho_h
    return rho_alpha**2

def sigma_transition(r_vals: np.ndarray, k_value: float, beta_value: float) -> np.ndarray:
    """
    Sigmoide de activación por curvatura.
    
    Convención elegida:
    - sigma ~ 0 en exterior (K << K_alpha)
    - sigma ~ 1 en interior fuerte (K >> K_alpha)

    Así la masa efectiva puede escribirse como interpolación entre:
    - exterior Schwarzschild: mu = 1
    - núcleo regular: mu = mu_core
    """
    K = kretschmann_schwarzschild(r_vals)
    K_alpha = K_alpha_from_k(k_value)

    x = K / K_alpha
    z = beta_value * (x - 1.0)

    # Protección numérica
    z = np.clip(z, -700.0, 700.0)

    return 1.0 / (1.0 + np.exp(-z))

def mu_core_profile(r_vals: np.ndarray, r0_value: float) -> np.ndarray:
    """
    Perfil central regular:
        mu_core(r) = r^3 / (r^3 + r0^3)

    Propiedades:
    - mu_core ~ r^3 cerca del centro
    - mu_core -> 1 en el exterior
    - 0 <= mu_core <= 1
    """
    return r_vals**3 / (r_vals**3 + r0_value**3)

def mu_alpha(r_vals: np.ndarray, k_value: float, beta_value: float, r0_value: float) -> np.ndarray:
    """
    Interpolación madura del modelo:

    - Exterior: mu_alpha -> 1
    - Interior: mu_alpha -> mu_core

    Usamos sigma como peso de la región de alta curvatura.
    """
    sigma = sigma_transition(r_vals, k_value, beta_value)
    mu_core = mu_core_profile(r_vals, r0_value)

    # Cuando sigma=0 -> exterior Schwarzschild -> mu=1
    # Cuando sigma=1 -> núcleo regular -> mu=mu_core
    mu = (1.0 - sigma) * 1.0 + sigma * mu_core

    return mu

def masa_efectiva(r_vals: np.ndarray, k_value: float, beta_value: float, r0_value: float) -> np.ndarray:
    """
    Masa efectiva regularizada:
        M_eff(r) = M * mu_alpha(r)
    """
    return M * mu_alpha(r_vals, k_value, beta_value, r0_value)

def f_metric(r_vals: np.ndarray, k_value: float, beta_value: float, r0_value: float) -> np.ndarray:
    """
    Función métrica:
        f(r) = 1 - 2 M_eff(r) / r
    """
    m_eff = masa_efectiva(r_vals, k_value, beta_value, r0_value)
    return 1.0 - (2.0 * m_eff / r_vals)

# ============================================================
# CÁLCULO DEL TENSOR EFECTIVO
# ============================================================

def derivada(y: np.ndarray, x_spacing: float) -> np.ndarray:
    """Derivada numérica central simple usando numpy.gradient."""
    return np.gradient(y, x_spacing)

m_eff = masa_efectiva(r, k, beta, r0)
mu = mu_alpha(r, k, beta, r0)
f = f_metric(r, k, beta, r0)

# ------------------------------------------------------------
# Densidad efectiva
#   rho = M_eff'(r) / (4 pi r^2)
# ------------------------------------------------------------
dm_eff_dr = derivada(m_eff, dr)
rho = dm_eff_dr / (4.0 * np.pi * r**2)

# ------------------------------------------------------------
# Presión radial
# En este tipo de ansatz suele salir:
#   p_r = -rho
# ------------------------------------------------------------
p_r = -rho

# ------------------------------------------------------------
# Presión tangencial
# A partir de conservación anisótropa:
#   p_t = p_r + (r/2) dp_r/dr
#
# Como p_r = -rho:
#   p_t = -rho - (r/2) d(rho)/dr
# ------------------------------------------------------------
d_rho_dr = derivada(rho, dr)
p_t = -rho - 0.5 * r * d_rho_dr

# ============================================================
# DIAGNÓSTICOS FÍSICOS
# ============================================================

K_vals = kretschmann_schwarzschild(r)
K_alpha_val = K_alpha_from_k(k)
sigma_vals = sigma_transition(r, k, beta)

# Condiciones útiles
NEC_t = rho + p_t              # NEC transversal
DEC_t = rho - np.abs(p_t)      # DEC transversal

# Buscar radio aproximado donde K = K_alpha
idx_transition = np.argmin(np.abs(K_vals - K_alpha_val))
r_transition = r[idx_transition]

# ============================================================
# VISUALIZACIÓN
# ============================================================

fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)

# ------------------------------------------------------------
# PANEL 1: masa efectiva y función de transición
# ------------------------------------------------------------
axes[0].plot(r / r_s, m_eff / M, color='blue', lw=2.2, label=r'Masa efectiva $M_{\mathrm{eff}}(r)/M$')
axes[0].plot(r / r_s, mu, color='purple', lw=1.8, alpha=0.9, label=r'$\mu_\alpha(r)$')
axes[0].plot(r / r_s, sigma_vals, color='green', lw=1.8, alpha=0.9, label=r'$\sigma(K/K_\alpha)$')
axes[0].axvline(1.0, color='red', linestyle='--', lw=1.5, label=r'Horizonte Schwarzschild $r=r_s$')
axes[0].axvline(r_transition / r_s, color='gray', linestyle=':', lw=1.5, label=r'Transición $K \simeq K_\alpha$')
axes[0].set_ylabel('Magnitud adimensional')
axes[0].set_title(f'Modelo Alpha maduro: masa efectiva y activación geométrica (k={k}, beta={beta})')
axes[0].grid(alpha=0.3)
axes[0].legend()

# ------------------------------------------------------------
# PANEL 2: densidad y presiones
# ------------------------------------------------------------
axes[1].plot(r / r_s, rho, color='black', lw=2.0, label=r'Densidad $\rho$')
axes[1].plot(r / r_s, p_r, color='steelblue', lw=1.8, linestyle='-.', label=r'Presión radial $p_r$')
axes[1].plot(r / r_s, p_t, color='orange', lw=2.0, linestyle='--', label=r'Presión tangencial $p_t$')
axes[1].axhline(0.0, color='gray', lw=1.0)
axes[1].axvline(1.0, color='red', linestyle='--', lw=1.2)
axes[1].axvline(r_transition / r_s, color='gray', linestyle=':', lw=1.2)
axes[1].set_ylabel('Magnitud física')
axes[1].set_title('Tensor energía-momento efectivo')
axes[1].grid(alpha=0.3)
axes[1].legend()

# ------------------------------------------------------------
# PANEL 3: NEC y DEC transversales
# ------------------------------------------------------------
axes[2].plot(r / r_s, NEC_t, color='darkgreen', lw=2.0, label=r'NEC transversal: $\rho + p_t$')
axes[2].plot(r / r_s, DEC_t, color='darkred', lw=2.0, linestyle='--', label=r'DEC transversal: $\rho - |p_t|$')
axes[2].axhline(0.0, color='gray', lw=1.0)
axes[2].axvline(1.0, color='red', linestyle='--', lw=1.2)
axes[2].axvline(r_transition / r_s, color='gray', linestyle=':', lw=1.2)
axes[2].set_xlabel(r'Distancia radial $r/r_s$')
axes[2].set_ylabel('Combinaciones de energía')
axes[2].set_title('Chequeo de condiciones de energía')
axes[2].grid(alpha=0.3)
axes[2].legend()

plt.tight_layout()
plt.show()

# ============================================================
# SALIDA DE CONTROL
# ============================================================

print("\n=== DIAGNÓSTICO DEL MODELO ALPHA MADURO ===\n")
print(f"Masa total ADM M = {M:.6f}")
print(f"Radio de Schwarzschild r_s = {r_s:.6f}")
print(f"Parámetro beta = {beta:.6f}")
print(f"Parámetro k = {k:.6f}")
print(f"Escala núcleo r0 = {r0:.6f}")
print(f"K_alpha = {K_alpha_val:.6e}")
print(f"Radio aproximado de transición K ~ K_alpha: r/r_s = {r_transition/r_s:.6f}")

print("\n--- CONTROL DE MASA EFECTIVA ---")
print(f"M_eff(centro) / M = {m_eff[0]/M:.6e}")
print(f"M_eff(max) / M    = {np.max(m_eff)/M:.6f}")
print(f"M_eff(exterior) / M = {m_eff[-1]/M:.6f}")

print("\n--- DENSIDAD Y PRESIONES ---")
print(f"rho_max = {np.max(rho):.6e}")
print(f"rho_min = {np.min(rho):.6e}")
print(f"|p_t|_max = {np.max(np.abs(p_t)):.6e}")

print("\n--- CONDICIONES DE ENERGÍA ---")
print(f"min(NEC_t) = {np.min(NEC_t):.6e}")
print(f"min(DEC_t) = {np.min(DEC_t):.6e}")