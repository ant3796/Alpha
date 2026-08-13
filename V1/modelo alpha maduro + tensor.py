import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# MODELO ALPHA MADURO + DERIVADAS ANALÍTICAS
# f(r), f'(r), f''(r) derivadas desde M_eff(r)=M*mu(r)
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
k = 30.0
Delta = 1.0
xi = 1.0

# =========================================================
# GEOMETRÍA BASE
# =========================================================

def r_s(M: float) -> float:
    return 2.0 * G * M / c**2

RS = r_s(M)

def rho_of_r(M: float, r: float) -> float:
    return 3.0 * M / (4.0 * np.pi * r**3)

def K_sch(M: float, r: float) -> float:
    return 48.0 * G**2 * M**2 / (c**4 * r**6)

def K_alpha(M: float, k: float) -> float:
    rho_h = rho_of_r(M, r_s(M))
    rho_alpha = k * rho_h
    return (G**2 / c**4) * rho_alpha**2

KA = K_alpha(M, k)

def L_alpha(M: float, KA: float) -> float:
    return (48.0 * G**2 * M**2 / (c**4 * KA))**(1.0 / 6.0)

LA = L_alpha(M, KA)

# =========================================================
# VARIABLE x(r)=K/K_alpha
# =========================================================

def x_ratio(r):
    r = np.asarray(r, dtype=float)
    return (LA / r)**6

def dx_dr(r):
    x = x_ratio(r)
    return -6.0 * x / r

def d2x_dr2(r):
    x = x_ratio(r)
    return 42.0 * x / (r**2)

# =========================================================
# TRANSICIÓN chi(x) y derivadas
# =========================================================

def chi_and_derivatives(x, Delta):
    """
    Devuelve chi(x), chi'(x), chi''(x)
    """
    x = np.asarray(x, dtype=float)

    chi = np.zeros_like(x)
    dchi = np.zeros_like(x)
    d2chi = np.zeros_like(x)

    mask_mid = (x > 1.0) & (x < 1.0 + Delta)
    mask_hi = x >= 1.0 + Delta

    # zona alta
    chi[mask_hi] = 1.0

    # zona de transición
    if np.any(mask_mid):
        s = (x[mask_mid] - 1.0) / Delta

        chi[mask_mid] = 6.0*s**5 - 15.0*s**4 + 10.0*s**3
        dchi[mask_mid] = (30.0*s**4 - 60.0*s**3 + 30.0*s**2) / Delta
        d2chi[mask_mid] = (120.0*s**3 - 180.0*s**2 + 60.0*s) / (Delta**2)

    return chi, dchi, d2chi

# =========================================================
# mu(x), mu_x, mu_xx
# =========================================================

def mu_of_x(x):
    chi, _, _ = chi_and_derivatives(x, Delta)
    return 1.0 - chi * (1.0 - xi * x**(-0.5))

def mu_x_of_x(x):
    chi, dchi, _ = chi_and_derivatives(x, Delta)
    return -dchi * (1.0 - xi * x**(-0.5)) - chi * (xi/2.0) * x**(-1.5)

def mu_xx_of_x(x):
    chi, dchi, d2chi = chi_and_derivatives(x, Delta)
    return (
        -d2chi * (1.0 - xi * x**(-0.5))
        - xi * dchi * x**(-1.5)
        + (3.0*xi/4.0) * chi * x**(-2.5)
    )

# =========================================================
# mu(r), mu'(r), mu''(r)
# =========================================================

def mu_alpha(r):
    x = x_ratio(r)
    return mu_of_x(x)

def dmu_dr(r):
    x = x_ratio(r)
    mux = mu_x_of_x(x)
    return mux * dx_dr(r)

def d2mu_dr2(r):
    x = x_ratio(r)
    mux = mu_x_of_x(x)
    muxx = mu_xx_of_x(x)
    xp = dx_dr(r)
    xpp = d2x_dr2(r)
    return muxx * (xp**2) + mux * xpp

# =========================================================
# M_eff(r)
# =========================================================

def M_eff(r):
    return M * mu_alpha(r)

# =========================================================
# f(r), f'(r), f''(r) ANALÍTICOS
# =========================================================

def f_alpha(r):
    mu = mu_alpha(r)
    return 1.0 - (RS / r) * mu

def df_dr(r):
    mu = mu_alpha(r)
    mup = dmu_dr(r)
    return (RS / r**2) * mu - (RS / r) * mup

def d2f_dr2(r):
    mu = mu_alpha(r)
    mup = dmu_dr(r)
    mupp = d2mu_dr2(r)
    return -(2.0 * RS / r**3) * mu + (2.0 * RS / r**2) * mup - (RS / r) * mupp

# =========================================================
# TENSOR EFECTIVO
# =========================================================

def rho_eff(r):
    f = f_alpha(r)
    fp = df_dr(r)
    return (1.0 - f - r * fp) / (8.0 * np.pi * G * r**2)

def p_r_eff(r):
    f = f_alpha(r)
    fp = df_dr(r)
    return (f - 1.0 + r * fp) / (8.0 * np.pi * G * r**2)

def p_t_eff(r):
    fp = df_dr(r)
    fpp = d2f_dr2(r)
    return (r * fpp + 2.0 * fp) / (16.0 * np.pi * G * r)

# =========================================================
# TEST LOCAL
# =========================================================

print("\n=== PARÁMETROS DEL MODELO ALPHA MADURO ===\n")
print(f"M                  = {M:.6e} kg")
print(f"r_s                = {RS:.6e} m")
print(f"K_alpha            = {KA:.6e}")
print(f"L_alpha            = {LA:.6e} m")
print(f"L_alpha / r_s      = {LA / RS:.6f}")
print(f"Delta              = {Delta:.6f}")
print(f"xi                 = {xi:.6f}\n")

test_factors = [20.0, 5.0, 2.0, 1.5, 1.1, 1.001, 0.9, 0.5, 0.1, 0.02, 0.01, 0.005]

print("=== TEST LOCAL: f, f', f'', rho, p_r, p_t ===\n")
for fac in test_factors:
    r = fac * RS
    f = f_alpha(r)
    fp = df_dr(r)
    fpp = d2f_dr2(r)
    rho = rho_eff(r)
    pr = p_r_eff(r)
    pt = p_t_eff(r)

    print(
        f"r = {fac:>6.3f} r_s | "
        f"f = {f:>12.6e} | "
        f"f' = {fp:>12.6e} | "
        f"f'' = {fpp:>12.6e} | "
        f"rho = {rho:>12.6e} | "
        f"p_r = {pr:>12.6e} | "
        f"p_t = {pt:>12.6e} | "
        f"rho+p_r = {(rho+pr):>12.6e}"
    )

# =========================================================
# GRÁFICAS
# =========================================================

r_vals = np.logspace(np.log10(1e-8 * RS), np.log10(20.0 * RS), 5000)

f_vals = f_alpha(r_vals)
rho_vals = rho_eff(r_vals)
pr_vals = p_r_eff(r_vals)
pt_vals = p_t_eff(r_vals)

nec_r_vals = rho_vals + pr_vals
nec_t_vals = rho_vals + pt_vals
dec_r_vals = rho_vals - np.abs(pr_vals)
dec_t_vals = rho_vals - np.abs(pt_vals)

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

axes[0, 0].semilogx(r_vals / RS, f_vals, label="modelo alpha maduro")
axes[0, 0].semilogx(r_vals / RS, 1.0 - RS / r_vals, "--", label="Schwarzschild")
axes[0, 0].set_xlabel("r / r_s")
axes[0, 0].set_ylabel("f(r)")
axes[0, 0].set_title("Función métrica")
axes[0, 0].legend()

axes[0, 1].semilogx(r_vals / RS, rho_vals, label="rho")
axes[0, 1].semilogx(r_vals / RS, pr_vals, label="p_r")
axes[0, 1].semilogx(r_vals / RS, pt_vals, label="p_t")
axes[0, 1].set_xlabel("r / r_s")
axes[0, 1].set_ylabel("Magnitud efectiva")
axes[0, 1].set_title("Tensor efectivo")
axes[0, 1].legend()

axes[1, 0].semilogx(r_vals / RS, nec_r_vals, label="rho + p_r")
axes[1, 0].semilogx(r_vals / RS, nec_t_vals, label="rho + p_t")
axes[1, 0].set_xlabel("r / r_s")
axes[1, 0].set_ylabel("NEC")
axes[1, 0].set_title("Condición nula de energía")
axes[1, 0].legend()

axes[1, 1].semilogx(r_vals / RS, dec_r_vals, label="rho - |p_r|")
axes[1, 1].semilogx(r_vals / RS, dec_t_vals, label="rho - |p_t|")
axes[1, 1].set_xlabel("r / r_s")
axes[1, 1].set_ylabel("DEC")
axes[1, 1].set_title("Condición dominante de energía")
axes[1, 1].legend()

plt.tight_layout()
# --- Figura separada: f(r) con rango extendido al centro ---
r_zoom = np.logspace(np.log10(1e-8 * RS), np.log10(20.0 * RS), 5000)
f_zoom = f_alpha(r_zoom)
f_sch  = 1.0 - RS / r_zoom

fig2, ax2 = plt.subplots(figsize=(10, 5))
ax2.semilogx(r_zoom / RS, f_zoom,  label="modelo alpha maduro", linewidth=2)
ax2.semilogx(r_zoom / RS, f_sch,  "--", label="Schwarzschild", linewidth=1.5)
ax2.axhline(0, color="gray", linewidth=0.8, linestyle=":")
ax2.axhline(1, color="green", linewidth=0.8, linestyle=":", label="f=1 (de Sitter esperado)")
ax2.set_xlabel("r / r_s")
ax2.set_ylabel("f(r)")
ax2.set_title("Función métrica — rango extendido al centro")
ax2.legend()
ax2.set_ylim(-10, 2)   # ajusta si hace falta
plt.tight_layout()
plt.show()
plt.show()