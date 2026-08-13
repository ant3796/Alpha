import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path

# ============================================================
# COSMOGÉNESIS ALPHA
# PASO 9 - UNIVERSALIDAD DE LA LEY DE ESCALA CRÍTICA
# ============================================================
#
# Objetivo:
#   Comprobar si la ley de escala encontrada en el Paso 8 depende
#   de la función de transición chi_Delta(x), o si es robusta
#   dentro de una familia de regularizaciones compactas suaves.
#
# Pregunta física:
#
#   ¿La apertura del doble horizonte:
#
#       r_+ - r_- ~ epsilon^(1/2)
#
#   y la supresión de la tasa interna:
#
#       gamma_- ~ epsilon^(1/2)
#
#   son propiedades universales de la bifurcación extremal,
#   o un artefacto de la smoothstep C2 concreta?
#
# Estrategia:
#
#   Para cada perfil de transición chi(s):
#
#       1. Construimos mu_alpha(x)
#       2. Refinamos kcrit resolviendo min_r f_alpha(r,k)=0
#       3. Analizamos la rama supercrítica k=kcrit(1+eps)
#       4. Ajustamos leyes de potencia:
#
#              width        ~ eps^p
#              gamma_-      ~ eps^q
#              |f_min|      ~ eps^s
#
#      5. Comparamos los exponentes entre perfiles.
#
# Perfiles probados:
#
#   - smoothstep_c1_cubic
#   - smoothstep_c2_quintic      <- perfil maduro actual
#   - smoothstep_c3_septic
#   - smoothstep_c4_nonic
#   - sinusoidal_compact
#
# Nota importante:
#   Para controlar bien el tensor efectivo en el modelo maduro,
#   las transiciones C2 o superiores son preferibles.
#   C1 y sinusoidal se incluyen como pruebas de robustez matemática.
#
# Este paso NO demuestra estabilidad dinámica completa.
# Sí comprueba universalidad geométrica/cinemática de la transición crítica.
# ============================================================


# ============================================================
# CONSTANTES FÍSICAS
# ============================================================

G = 6.67430e-11
c = 299792458.0
M_sun = 1.98847e30

M = 10.0 * M_sun


# ============================================================
# PARÁMETROS BASE
# ============================================================

Delta = 1.0
xi = 1.0

# Referencia obtenida en Paso 8 para C2.
# Se usa solo como centro inicial de búsqueda.
KCRIT_REFERENCE = 26.81910056848

OUTPUT_RESULTS_CSV = Path("paso9_universalidad_ley_escala_resultados.csv")
OUTPUT_FITS_CSV = Path("paso9_universalidad_ley_escala_ajustes.csv")

MAKE_PLOTS = True


# ============================================================
# FUNCIONES DE TRANSICIÓN
# ============================================================

def chi_c1_cubic(s):
    """
    Smoothstep cúbica C1:

        chi(s) = 3s^2 - 2s^3

    Propiedades:
        chi(0)=0, chi(1)=1
        chi'(0)=chi'(1)=0

    No es C2 en los extremos. Se incluye como prueba diagnóstica,
    pero no es la transición más limpia para tensor efectivo.
    """
    return 3.0 * s**2 - 2.0 * s**3


def chi_c2_quintic(s):
    """
    Smoothstep quíntica C2:

        chi(s) = 6s^5 - 15s^4 + 10s^3

    Es la transición usada en el modelo alpha maduro actual.
    """
    return 6.0 * s**5 - 15.0 * s**4 + 10.0 * s**3


def chi_c3_septic(s):
    """
    Smoothstep séptica C3:

        chi(s) = 35s^4 - 84s^5 + 70s^6 - 20s^7

    Tiene derivadas hasta tercer orden nulas en los extremos.
    """
    return 35.0 * s**4 - 84.0 * s**5 + 70.0 * s**6 - 20.0 * s**7


def chi_c4_nonic(s):
    """
    Smoothstep nónica C4:

        chi(s) = 126s^5 - 420s^6 + 540s^7 - 315s^8 + 70s^9

    Tiene derivadas hasta cuarto orden nulas en los extremos.
    """
    return (
        126.0 * s**5
        - 420.0 * s**6
        + 540.0 * s**7
        - 315.0 * s**8
        + 70.0 * s**9
    )


def chi_sinusoidal_compact(s):
    """
    Transición senoidal compacta:

        chi(s) = 1/2 - 1/2 cos(pi s)

    Tiene primera derivada nula en los extremos.
    Su segunda derivada no empalma igual que una smoothstep C2.
    Se usa como prueba adicional.
    """
    return 0.5 - 0.5 * np.cos(np.pi * s)


TRANSITION_PROFILES = [
    {
        "name": "smoothstep_c1_cubic",
        "family": "compact_polynomial",
        "regularity": "C1",
        "chi": chi_c1_cubic,
        "physically_preferred": False,
    },
    {
        "name": "smoothstep_c2_quintic",
        "family": "compact_polynomial",
        "regularity": "C2",
        "chi": chi_c2_quintic,
        "physically_preferred": True,
    },
    {
        "name": "smoothstep_c3_septic",
        "family": "compact_polynomial",
        "regularity": "C3",
        "chi": chi_c3_septic,
        "physically_preferred": True,
    },
    {
        "name": "smoothstep_c4_nonic",
        "family": "compact_polynomial",
        "regularity": "C4",
        "chi": chi_c4_nonic,
        "physically_preferred": True,
    },
    {
        "name": "sinusoidal_compact",
        "family": "compact_trigonometric",
        "regularity": "C1_effective",
        "chi": chi_sinusoidal_compact,
        "physically_preferred": False,
    },
]


# ============================================================
# FUNCIONES BASE DEL MODELO
# ============================================================

def r_s(M: float) -> float:
    """
    Radio de Schwarzschild:

        r_s = 2GM/c^2
    """
    return 2.0 * G * M / c**2


def rho_mean(M: float, r: float) -> float:
    """
    Densidad media dentro de una esfera:

        rho = 3M/(4*pi*r^3)
    """
    return 3.0 * M / (4.0 * np.pi * r**3)


def K_alpha(M: float, k: float) -> float:
    """
    Curvatura crítica alpha:

        K_alpha = (G^2/c^4) * rho_alpha^2
        rho_alpha = k * rho(r_s)
    """
    rs = r_s(M)
    rho_h = rho_mean(M, rs)
    rho_a = k * rho_h

    return (G**2 / c**4) * rho_a**2


def L_alpha(M: float, k: float) -> float:
    """
    Escala L_alpha definida mediante:

        x(r) = K_Sch/K_alpha = (L_alpha/r)^6
    """
    Ka = K_alpha(M, k)

    return (48.0 * G**2 * M**2 / (c**4 * Ka)) ** (1.0 / 6.0)


def Lambda_eff(M: float, k: float, xi: float) -> float:
    """
    Constante cosmológica efectiva del núcleo alpha:

        Lambda_eff = 6GM xi / (c^2 L_alpha^3)
    """
    La = L_alpha(M, k)

    return 6.0 * G * M * xi / (c**2 * La**3)


# ============================================================
# MODELO ALPHA MADURO PARAMETRIZADO POR PERFIL
# ============================================================

def chi_delta_from_x(x, Delta: float, chi_profile):
    """
    Construye chi_Delta(x) por tramos:

        chi = 0                si x <= 1
        chi = chi_profile(s)   si 1 < x < 1 + Delta
        chi = 1                si x >= 1 + Delta

    donde:

        s = (x - 1)/Delta

    Esto preserva exterior exacto Schwarzschild para x<=1.
    """
    x_arr = np.asarray(x, dtype=float)

    scalar_input = False
    if x_arr.ndim == 0:
        x_arr = x_arr.reshape(1)
        scalar_input = True

    chi = np.zeros_like(x_arr)

    mask_mid = (x_arr > 1.0) & (x_arr < 1.0 + Delta)
    mask_high = x_arr >= 1.0 + Delta

    chi[mask_high] = 1.0

    if np.any(mask_mid):
        s = (x_arr[mask_mid] - 1.0) / Delta
        chi[mask_mid] = chi_profile(s)

    if scalar_input:
        return float(chi[0])

    return chi


def x_ratio(M: float, r, k: float):
    """
    Cociente de curvaturas:

        x(r) = (L_alpha/r)^6
    """
    La = L_alpha(M, k)
    r_arr = np.asarray(r, dtype=float)

    return (La / r_arr) ** 6


def mu_alpha(M: float, r, k: float, Delta: float, xi: float, chi_profile):
    """
    Perfil de masa efectiva:

        mu_alpha(x) = 1 - chi_Delta(x) [1 - xi*x^(-1/2)]

    Exterior:
        chi=0 -> mu=1

    Interior:
        chi=1 -> mu=xi*x^(-1/2)=xi*(r/L)^3
    """
    r_arr = np.asarray(r, dtype=float)

    scalar_input = False
    if r_arr.ndim == 0:
        r_arr = r_arr.reshape(1)
        scalar_input = True

    x = x_ratio(M, r_arr, k)
    chi = chi_delta_from_x(x, Delta, chi_profile)

    mu = 1.0 - chi * (1.0 - xi * x**(-0.5))

    if scalar_input:
        return float(mu[0])

    return mu


def f_alpha(M: float, r, k: float, Delta: float, xi: float, chi_profile):
    """
    Función métrica:

        f_alpha(r) = 1 - r_s*mu_alpha(r)/r
    """
    r_arr = np.asarray(r, dtype=float)

    scalar_input = False
    if r_arr.ndim == 0:
        r_arr = r_arr.reshape(1)
        scalar_input = True

    rs = r_s(M)
    mu = mu_alpha(M, r_arr, k, Delta, xi, chi_profile)

    f = 1.0 - (rs * mu / r_arr)

    if scalar_input:
        return float(f[0])

    return f


# ============================================================
# DERIVADAS NUMÉRICAS
# ============================================================

def derivative_5_point(func, x: float, h: float) -> float:
    """
    Derivada primera con stencil centrado de 5 puntos.
    """
    return (
        -func(x + 2.0 * h)
        + 8.0 * func(x + h)
        - 8.0 * func(x - h)
        + func(x - 2.0 * h)
    ) / (12.0 * h)


def second_derivative_5_point(func, x: float, h: float) -> float:
    """
    Derivada segunda con stencil centrado de 5 puntos.
    """
    return (
        -func(x + 2.0 * h)
        + 16.0 * func(x + h)
        - 30.0 * func(x)
        + 16.0 * func(x - h)
        - func(x - 2.0 * h)
    ) / (12.0 * h**2)


# ============================================================
# MINIMIZACIÓN
# ============================================================

def golden_section_minimize(func, a: float, b: float, tol: float = 1e-10, max_iter: int = 300):
    """
    Minimización por sección áurea.
    No requiere scipy.
    """
    gr = (np.sqrt(5.0) - 1.0) / 2.0

    c1 = b - gr * (b - a)
    c2 = a + gr * (b - a)

    f1 = func(c1)
    f2 = func(c2)

    for _ in range(max_iter):
        if abs(b - a) < tol:
            break

        if f1 > f2:
            a = c1
            c1 = c2
            f1 = f2
            c2 = a + gr * (b - a)
            f2 = func(c2)
        else:
            b = c2
            c2 = c1
            f2 = f1
            c1 = b - gr * (b - a)
            f1 = func(c1)

    x_min = 0.5 * (a + b)
    f_min = func(x_min)

    return x_min, f_min


def find_minimum_f(M: float, k: float, Delta: float, xi: float, chi_profile):
    """
    Encuentra el mínimo relevante de f_alpha(r).

    Método:
        1. malla mixta para localizar el valle;
        2. refinamiento local por sección áurea.
    """
    rs = r_s(M)
    La = L_alpha(M, k)

    r_lower = 1e-5 * rs
    r_upper = max(4.0 * rs, 3.0 * La)

    r_log = np.logspace(np.log10(r_lower), np.log10(r_upper), 9000)
    r_lin_rs = np.linspace(0.4 * rs, 1.6 * rs, 14000)
    r_lin_La = np.linspace(0.4 * La, 1.6 * La, 14000)

    r_grid = np.unique(np.sort(np.concatenate([r_log, r_lin_rs, r_lin_La])))

    f_grid = f_alpha(M, r_grid, k, Delta, xi, chi_profile)

    idx = int(np.nanargmin(f_grid))

    i0 = max(0, idx - 25)
    i1 = min(len(r_grid) - 1, idx + 25)

    a = float(r_grid[i0])
    b = float(r_grid[i1])

    def f_scalar(r):
        return f_alpha(M, r, k, Delta, xi, chi_profile)

    r_min, f_min = golden_section_minimize(
        f_scalar,
        a,
        b,
        tol=1e-12 * rs,
        max_iter=300
    )

    return r_min, f_min


# ============================================================
# REFINAMIENTO DE kcrit
# ============================================================

def min_f_for_k(k: float, chi_profile) -> float:
    """
    Calcula min_r f_alpha(r,k) para un perfil concreto.
    """
    _, fmin = find_minimum_f(M, k, Delta, xi, chi_profile)
    return fmin


def refine_kcrit_for_profile(
    chi_profile,
    k_initial: float = KCRIT_REFERENCE,
    rel_width: float = 0.25,
    tol_k: float = 1e-12,
):
    """
    Refina kcrit resolviendo:

        min_r f_alpha(r,k)=0

    para una transición concreta.
    """
    a = k_initial * (1.0 - rel_width)
    b = k_initial * (1.0 + rel_width)

    fa = min_f_for_k(a, chi_profile)
    fb = min_f_for_k(b, chi_profile)

    attempts = 0

    while fa * fb > 0.0 and attempts < 10:
        rel_width *= 1.5
        a = k_initial * (1.0 - rel_width)
        b = k_initial * (1.0 + rel_width)

        if a <= 0.5:
            a = 0.5

        fa = min_f_for_k(a, chi_profile)
        fb = min_f_for_k(b, chi_profile)

        attempts += 1

    if fa * fb > 0.0:
        raise RuntimeError(
            "No se pudo encerrar kcrit para este perfil. "
            "Prueba a ampliar rel_width o revisar el perfil."
        )

    left = a
    right = b
    f_left = fa

    for _ in range(120):
        mid = 0.5 * (left + right)
        f_mid = min_f_for_k(mid, chi_profile)

        if abs(f_mid) < 1e-13 or abs(right - left) < tol_k:
            kcrit = mid
            rcrit, fcrit = find_minimum_f(M, kcrit, Delta, xi, chi_profile)
            return kcrit, rcrit, fcrit

        if f_left * f_mid <= 0.0:
            right = mid
        else:
            left = mid
            f_left = f_mid

    kcrit = 0.5 * (left + right)
    rcrit, fcrit = find_minimum_f(M, kcrit, Delta, xi, chi_profile)

    return kcrit, rcrit, fcrit


# ============================================================
# BÚSQUEDA DE HORIZONTES DESDE EL MÍNIMO
# ============================================================

def bisection_root(func, a: float, b: float, tol: float = 1e-12, max_iter: int = 300):
    """
    Raíz por bisección en intervalo con cambio de signo.
    """
    fa = func(a)
    fb = func(b)

    if abs(fa) < 1e-15:
        return a

    if abs(fb) < 1e-15:
        return b

    if fa * fb > 0.0:
        raise ValueError("El intervalo no encierra raíz.")

    left = a
    right = b
    f_left = fa

    for _ in range(max_iter):
        mid = 0.5 * (left + right)
        f_mid = func(mid)

        if abs(f_mid) < 1e-15 or abs(right - left) < tol:
            return mid

        if f_left * f_mid <= 0.0:
            right = mid
        else:
            left = mid
            f_left = f_mid

    return 0.5 * (left + right)


def find_two_horizons_from_minimum(
    M: float,
    k: float,
    Delta: float,
    xi: float,
    chi_profile,
    rmin: float,
    fmin: float,
):
    """
    Encuentra r_- y r_+ partiendo del mínimo.

    Optimizado para la región supercrítica cercana al extremal.
    """
    rs = r_s(M)

    if fmin >= 0.0:
        return np.nan, np.nan

    def f_scalar(r):
        return f_alpha(M, r, k, Delta, xi, chi_profile)

    step0 = 1e-10 * rs

    # Buscar punto positivo a la izquierda.
    step = step0
    left_outer = rmin - step

    for _ in range(350):
        if left_outer <= 1e-8 * rs:
            break

        if f_scalar(left_outer) > 0.0:
            break

        step *= 1.5
        left_outer = rmin - step

    if left_outer <= 0.0 or f_scalar(left_outer) <= 0.0:
        return np.nan, np.nan

    try:
        r_minus = bisection_root(
            f_scalar,
            left_outer,
            rmin,
            tol=1e-12 * rs,
            max_iter=300
        )
    except Exception:
        return np.nan, np.nan

    # Buscar punto positivo a la derecha.
    step = step0
    right_outer = rmin + step

    for _ in range(350):
        if right_outer > 5.0 * rs:
            break

        if f_scalar(right_outer) > 0.0:
            break

        step *= 1.5
        right_outer = rmin + step

    if f_scalar(right_outer) <= 0.0:
        return np.nan, np.nan

    try:
        r_plus = bisection_root(
            f_scalar,
            rmin,
            right_outer,
            tol=1e-12 * rs,
            max_iter=300
        )
    except Exception:
        return np.nan, np.nan

    return r_minus, r_plus


# ============================================================
# DIAGNÓSTICO SUPERCRÍTICO
# ============================================================

def schwarzschild_gamma(M: float) -> float:
    """
    Escala temporal Schwarzschild:

        gamma_S = c/(2r_s)
    """
    rs = r_s(M)

    return c / (2.0 * rs)


def analyze_supercritical_case(
    profile_name: str,
    profile_family: str,
    regularity: str,
    physically_preferred: bool,
    chi_profile,
    k: float,
    kcrit: float,
    rcrit: float,
    fcrit: float,
):
    """
    Analiza un valor k=kcrit(1+eps) para un perfil concreto.
    """
    rs = r_s(M)

    rmin, fmin = find_minimum_f(M, k, Delta, xi, chi_profile)

    r_minus, r_plus = find_two_horizons_from_minimum(
        M,
        k,
        Delta,
        xi,
        chi_profile,
        rmin,
        fmin
    )

    def f_scalar(r):
        return f_alpha(M, r, k, Delta, xi, chi_profile)

    gamma_s = schwarzschild_gamma(M)

    fp_minus = np.nan
    fp_plus = np.nan
    gamma_minus = np.nan
    gamma_plus = np.nan

    if np.isfinite(r_minus) and np.isfinite(r_plus):
        h = 1e-7 * rs

        fp_minus = derivative_5_point(f_scalar, r_minus, h)
        fp_plus = derivative_5_point(f_scalar, r_plus, h)

        gamma_minus = 0.5 * c * abs(fp_minus)
        gamma_plus = 0.5 * c * abs(fp_plus)

    row = {
        "profile": profile_name,
        "family": profile_family,
        "regularity": regularity,
        "physically_preferred": physically_preferred,
        "Delta": float(Delta),
        "xi": float(xi),
        "k": float(k),
        "kcrit": float(kcrit),
        "eps": float(k / kcrit - 1.0),
        "delta_k": float(k - kcrit),
        "rcrit_over_rs": float(rcrit / rs),
        "fcrit": float(fcrit),
        "Lcrit_over_rs": float(L_alpha(M, kcrit) / rs),
        "Lambda_eff_crit": float(Lambda_eff(M, kcrit, xi)),
        "L_alpha_over_rs": float(L_alpha(M, k) / rs),
        "Lambda_eff": float(Lambda_eff(M, k, xi)),
        "r_min_over_rs": float(rmin / rs),
        "f_min": float(fmin),
        "abs_f_min": float(abs(fmin)),
        "r_minus_over_rs": float(r_minus / rs) if np.isfinite(r_minus) else np.nan,
        "r_plus_over_rs": float(r_plus / rs) if np.isfinite(r_plus) else np.nan,
        "width_over_rs": float((r_plus - r_minus) / rs) if np.isfinite(r_minus) and np.isfinite(r_plus) else np.nan,
        "rminus_minus_rcrit_over_rs": float((r_minus - rcrit) / rs) if np.isfinite(r_minus) else np.nan,
        "rplus_minus_rcrit_over_rs": float((r_plus - rcrit) / rs) if np.isfinite(r_plus) else np.nan,
        "fp_minus": float(fp_minus) if np.isfinite(fp_minus) else np.nan,
        "fp_plus": float(fp_plus) if np.isfinite(fp_plus) else np.nan,
        "gamma_minus": float(gamma_minus) if np.isfinite(gamma_minus) else np.nan,
        "gamma_plus": float(gamma_plus) if np.isfinite(gamma_plus) else np.nan,
        "gamma_minus_over_schw": float(gamma_minus / gamma_s) if np.isfinite(gamma_minus) else np.nan,
        "gamma_plus_over_schw": float(gamma_plus / gamma_s) if np.isfinite(gamma_plus) else np.nan,
    }

    return row


# ============================================================
# AJUSTES DE LEY DE POTENCIA
# ============================================================

def fit_power_law(x, y, label: str):
    """
    Ajusta:

        y = C x^p

    mediante regresión lineal en log10.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x > 0.0)
        & (y > 0.0)
    )

    x = x[mask]
    y = y[mask]

    if len(x) < 3:
        return {
            "label": label,
            "p": np.nan,
            "C": np.nan,
            "r2": np.nan,
            "n": len(x),
        }

    lx = np.log10(x)
    ly = np.log10(y)

    p, logC = np.polyfit(lx, ly, 1)

    C = 10.0 ** logC

    ly_pred = p * lx + logC

    ss_res = np.sum((ly - ly_pred) ** 2)
    ss_tot = np.sum((ly - np.mean(ly)) ** 2)

    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else np.nan

    return {
        "label": label,
        "p": float(p),
        "C": float(C),
        "r2": float(r2),
        "n": int(len(x)),
    }


def fit_profile_results(profile_rows, eps_min=None, eps_max=None):
    """
    Ajusta width, gamma y fmin para un perfil.

    Permite restringir a una ventana de eps.
    """
    rows = profile_rows

    if eps_min is not None and eps_max is not None:
        rows = [
            row for row in profile_rows
            if np.isfinite(row["eps"]) and eps_min <= row["eps"] <= eps_max
        ]

    eps = np.array([row["eps"] for row in rows], dtype=float)
    width = np.array([row["width_over_rs"] for row in rows], dtype=float)
    gamma = np.array([row["gamma_minus_over_schw"] for row in rows], dtype=float)
    abs_fmin = np.array([row["abs_f_min"] for row in rows], dtype=float)

    fits = [
        fit_power_law(eps, width, "width_over_rs"),
        fit_power_law(eps, gamma, "gamma_minus_over_schw"),
        fit_power_law(eps, abs_fmin, "abs_f_min"),
    ]

    for fit in fits:
        fit["eps_min"] = eps_min if eps_min is not None else np.nan
        fit["eps_max"] = eps_max if eps_max is not None else np.nan

    return fits


def fit_gamma_vs_width(profile_rows):
    """
    Comprueba:

        gamma_- ~ width^p

    Si p≈1, gamma y width escalan igual con eps.
    """
    width = np.array([row["width_over_rs"] for row in profile_rows], dtype=float)
    gamma = np.array([row["gamma_minus_over_schw"] for row in profile_rows], dtype=float)

    fit = fit_power_law(width, gamma, "gamma_vs_width")

    return fit


# ============================================================
# GUARDADO CSV
# ============================================================

def save_results_csv(results, filename: Path):
    """
    Guarda resultados completos.
    """
    fieldnames = [
        "profile",
        "family",
        "regularity",
        "physically_preferred",
        "Delta",
        "xi",
        "k",
        "kcrit",
        "eps",
        "delta_k",
        "rcrit_over_rs",
        "fcrit",
        "Lcrit_over_rs",
        "Lambda_eff_crit",
        "L_alpha_over_rs",
        "Lambda_eff",
        "r_min_over_rs",
        "f_min",
        "abs_f_min",
        "r_minus_over_rs",
        "r_plus_over_rs",
        "width_over_rs",
        "rminus_minus_rcrit_over_rs",
        "rplus_minus_rcrit_over_rs",
        "fp_minus",
        "fp_plus",
        "gamma_minus",
        "gamma_plus",
        "gamma_minus_over_schw",
        "gamma_plus_over_schw",
    ]

    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for row in results:
            safe_row = {}
            for key in fieldnames:
                safe_row[key] = row.get(key, np.nan)
            writer.writerow(safe_row)

    print(f"\nResultados guardados en: {filename.resolve()}")


def save_fits_csv(fits, filename: Path):
    """
    Guarda ajustes.
    """
    fieldnames = [
        "profile",
        "family",
        "regularity",
        "physically_preferred",
        "fit_window",
        "eps_min",
        "eps_max",
        "label",
        "p",
        "C",
        "r2",
        "n",
    ]

    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for row in fits:
            safe_row = {}
            for key in fieldnames:
                safe_row[key] = row.get(key, np.nan)
            writer.writerow(safe_row)

    print(f"Ajustes guardados en: {filename.resolve()}")


# ============================================================
# GRÁFICAS
# ============================================================

def plot_profile_scaling(profile_name, profile_rows, profile_fits):
    """
    Dibuja curvas log-log para un perfil.
    """
    eps = np.array([row["eps"] for row in profile_rows], dtype=float)

    data_map = {
        "width_over_rs": (
            np.array([row["width_over_rs"] for row in profile_rows], dtype=float),
            r"$(r_+-r_-)/r_s$",
            r"referencia $p=1/2$",
            0.5,
        ),
        "gamma_minus_over_schw": (
            np.array([row["gamma_minus_over_schw"] for row in profile_rows], dtype=float),
            r"$\gamma_-/\gamma_{\rm Schw}$",
            r"referencia $p=1/2$",
            0.5,
        ),
        "abs_f_min": (
            np.array([row["abs_f_min"] for row in profile_rows], dtype=float),
            r"$|f_{\min}|$",
            r"referencia $p=1$",
            1.0,
        ),
    }

    fit_map = {
        fit["label"]: fit
        for fit in profile_fits
        if fit.get("fit_window") == "global"
    }

    for label, (y, ylabel, ref_label, ref_power) in data_map.items():
        fit = fit_map.get(label)

        if fit is None:
            continue

        mask = (
            np.isfinite(eps)
            & np.isfinite(y)
            & (eps > 0.0)
            & (y > 0.0)
        )

        if np.sum(mask) < 3:
            continue

        x_plot = eps[mask]
        y_plot = y[mask]

        x_line = np.logspace(
            np.log10(np.min(x_plot)),
            np.log10(np.max(x_plot)),
            300
        )

        y_line = fit["C"] * x_line ** fit["p"]

        ref_y = y_line[0] * (x_line / x_line[0]) ** ref_power

        plt.figure(figsize=(10, 6))
        plt.loglog(x_plot, y_plot, "o", label="datos")
        plt.loglog(
            x_line,
            y_line,
            "--",
            label=rf"ajuste: $p={fit['p']:.4f}$, $R^2={fit['r2']:.5f}$"
        )
        plt.loglog(x_line, ref_y, ":", label=ref_label)

        plt.xlabel(r"$\epsilon=k/k_c-1$")
        plt.ylabel(ylabel)
        plt.title(f"Paso 9 - {profile_name}: {label}")
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()


def plot_exponent_summary(all_fits):
    """
    Resume exponentes por perfil en una gráfica.
    """
    # Usamos la ventana cercana porque es la más asintótica.
    close_fits = [
        fit for fit in all_fits
        if fit.get("fit_window") == "close"
        and fit["label"] in ["width_over_rs", "gamma_minus_over_schw", "abs_f_min"]
    ]

    profiles = []
    for fit in close_fits:
        if fit["profile"] not in profiles:
            profiles.append(fit["profile"])

    if not profiles:
        return

    labels = ["width_over_rs", "gamma_minus_over_schw", "abs_f_min"]

    x = np.arange(len(profiles))
    width_bar = 0.25

    plt.figure(figsize=(12, 6))

    for j, label in enumerate(labels):
        values = []

        for profile in profiles:
            match = [
                fit for fit in close_fits
                if fit["profile"] == profile and fit["label"] == label
            ]

            if match:
                values.append(match[0]["p"])
            else:
                values.append(np.nan)

        plt.bar(x + (j - 1) * width_bar, values, width_bar, label=label)

    plt.axhline(0.5, linestyle="--", label="referencia 1/2")
    plt.axhline(1.0, linestyle=":", label="referencia 1")

    plt.xticks(x, profiles, rotation=25, ha="right")
    plt.ylabel("exponente p")
    plt.title("Paso 9 - Exponentes críticos por perfil de transición")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# REPORTES
# ============================================================

def print_profile_header(profile, kcrit, rcrit, fcrit):
    """
    Imprime cabecera por perfil.
    """
    rs = r_s(M)

    print("\n============================================================")
    print(f"PERFIL: {profile['name']}")
    print("============================================================")
    print(f"Familia                  = {profile['family']}")
    print(f"Regularidad              = {profile['regularity']}")
    print(f"Preferido físicamente    = {profile['physically_preferred']}")
    print("------------------------------------------------------------")
    print(f"kcrit                    = {kcrit:.12e}")
    print(f"rcrit/r_s                = {rcrit / rs:.12e}")
    print(f"fcrit                    = {fcrit:.12e}")
    print(f"Lcrit/r_s                = {L_alpha(M, kcrit) / rs:.12e}")
    print(f"Lambda_eff_crit          = {Lambda_eff(M, kcrit, xi):.12e} m^-2")
    print("============================================================")


def print_profile_rows(profile_rows):
    """
    Imprime tabla compacta por perfil.
    """
    print("\n------------------------------------------------------------")
    print("Rama supercrítica")
    print("------------------------------------------------------------")
    print(
        f"{'eps':>12s} | "
        f"{'fmin':>12s} | "
        f"{'width/rs':>12s} | "
        f"{'gamma-/Schw':>14s}"
    )
    print("-" * 62)

    for row in profile_rows:
        print(
            f"{row['eps']:12.3e} | "
            f"{row['f_min']:12.3e} | "
            f"{row['width_over_rs']:12.3e} | "
            f"{row['gamma_minus_over_schw']:14.3e}"
        )


def print_fits_table(profile_name, fits):
    """
    Imprime ajustes de un perfil.
    """
    print("\n------------------------------------------------------------")
    print(f"AJUSTES: {profile_name}")
    print("------------------------------------------------------------")
    print(
        f"{'ventana':12s} | "
        f"{'magnitud':28s} | "
        f"{'p':>10s} | "
        f"{'R^2':>10s} | "
        f"{'N':>4s}"
    )
    print("-" * 78)

    for fit in fits:
        print(
            f"{fit['fit_window']:12s} | "
            f"{fit['label']:28s} | "
            f"{fit['p']:10.6f} | "
            f"{fit['r2']:10.6f} | "
            f"{fit['n']:4d}"
        )


def print_global_interpretation(all_fits):
    """
    Interpreta la universalidad.
    """
    close_fits = [
        fit for fit in all_fits
        if fit.get("fit_window") == "close"
    ]

    profiles = sorted(set(fit["profile"] for fit in close_fits))

    print("\n============================================================")
    print("LECTURA GLOBAL DEL PASO 9")
    print("============================================================")
    print("Criterio esperado de universalidad cerca del crítico:")
    print("    width        -> p ≈ 0.5")
    print("    gamma_-      -> p ≈ 0.5")
    print("    |f_min|      -> p ≈ 1.0")
    print("------------------------------------------------------------")

    universal_count = 0
    preferred_count = 0
    preferred_ok_count = 0

    for profile in profiles:
        fits_p = [fit for fit in close_fits if fit["profile"] == profile]

        fmap = {fit["label"]: fit for fit in fits_p}

        p_width = fmap.get("width_over_rs", {}).get("p", np.nan)
        p_gamma = fmap.get("gamma_minus_over_schw", {}).get("p", np.nan)
        p_fmin = fmap.get("abs_f_min", {}).get("p", np.nan)

        physically_preferred = bool(fits_p[0]["physically_preferred"]) if fits_p else False

        width_ok = np.isfinite(p_width) and abs(p_width - 0.5) < 0.08
        gamma_ok = np.isfinite(p_gamma) and abs(p_gamma - 0.5) < 0.10
        fmin_ok = np.isfinite(p_fmin) and abs(p_fmin - 1.0) < 0.08

        ok = width_ok and gamma_ok and fmin_ok

        if ok:
            universal_count += 1

        if physically_preferred:
            preferred_count += 1
            if ok:
                preferred_ok_count += 1

        print(
            f"{profile:28s} | "
            f"preferred={str(physically_preferred):5s} | "
            f"p_width={p_width:8.5f} | "
            f"p_gamma={p_gamma:8.5f} | "
            f"p_fmin={p_fmin:8.5f} | "
            f"OK={ok}"
        )

    print("------------------------------------------------------------")
    print(f"Perfiles compatibles             = {universal_count}/{len(profiles)}")
    print(f"Perfiles físicamente preferidos  = {preferred_ok_count}/{preferred_count}")

    if preferred_count > 0 and preferred_ok_count == preferred_count:
        print("Resultado fuerte:")
        print("    La ley de escala parece robusta en las transiciones C2 o superiores.")
        print("    Esto sugiere que la bifurcación extremal no es un artefacto")
        print("    de la smoothstep quíntica concreta.")
    elif universal_count >= max(1, len(profiles) - 1):
        print("Resultado muy bueno:")
        print("    Casi todos los perfiles obedecen la misma ley de escala.")
        print("    Revisar solo los perfiles que fallen por posible falta de suavidad.")
    else:
        print("Resultado mixto:")
        print("    La ley podría depender de detalles de la transición.")
        print("    Conviene revisar perfiles, tolerancias y regularidad.")

    print("------------------------------------------------------------")
    print("Advertencia científica:")
    print("    Universalidad geométrica/cinemática no equivale todavía a")
    print("    estabilidad dinámica completa ni a nueva física demostrada.")
    print("    Pero sí sería una señal fuerte de estructura crítica robusta.")
    print("============================================================\n")


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

if __name__ == "__main__":

    print("\n============================================================")
    print("COSMOGÉNESIS ALPHA - PASO 9")
    print("UNIVERSALIDAD DE LA LEY DE ESCALA CRÍTICA")
    print("============================================================")
    print(f"M/M_sun     = {M / M_sun:.6f}")
    print(f"r_s         = {r_s(M):.12e} m")
    print(f"Delta       = {Delta:.12e}")
    print(f"xi          = {xi:.12e}")
    print("============================================================\n")

    eps_values = np.array([
        1e-6,
        2e-6,
        5e-6,
        1e-5,
        2e-5,
        5e-5,
        1e-4,
        2e-4,
        5e-4,
        1e-3,
        2e-3,
        5e-3,
        1e-2,
        2e-2,
        5e-2,
        1e-1,
    ])

    all_results = []
    all_fits = []

    windows = [
        ("global", None, None),
        ("close", 1e-6, 1e-3),
        ("medium", 1e-5, 1e-2),
        ("wide", 1e-4, 1e-1),
    ]

    for profile in TRANSITION_PROFILES:
        name = profile["name"]
        family = profile["family"]
        regularity = profile["regularity"]
        physically_preferred = profile["physically_preferred"]
        chi_profile = profile["chi"]

        print(f"\n>>> Analizando perfil: {name}")

        try:
            kcrit, rcrit, fcrit = refine_kcrit_for_profile(
                chi_profile,
                k_initial=KCRIT_REFERENCE,
                rel_width=0.25,
                tol_k=1e-12
            )
        except Exception as exc:
            print(f"[ERROR] No se pudo refinar kcrit para {name}: {exc}")
            continue

        print_profile_header(profile, kcrit, rcrit, fcrit)

        profile_rows = []

        for eps in eps_values:
            k = kcrit * (1.0 + eps)

            row = analyze_supercritical_case(
                profile_name=name,
                profile_family=family,
                regularity=regularity,
                physically_preferred=physically_preferred,
                chi_profile=chi_profile,
                k=k,
                kcrit=kcrit,
                rcrit=rcrit,
                fcrit=fcrit
            )

            profile_rows.append(row)
            all_results.append(row)

            print(
                f"eps={eps:.3e} | "
                f"k={k:.12f} | "
                f"fmin={row['f_min']:+.3e} | "
                f"width={row['width_over_rs']:.3e} | "
                f"gamma-/Schw={row['gamma_minus_over_schw']:.3e}"
            )

        print_profile_rows(profile_rows)

        profile_fits = []

        for fit_window, eps_min, eps_max in windows:
            fits = fit_profile_results(profile_rows, eps_min, eps_max)

            for fit in fits:
                fit["profile"] = name
                fit["family"] = family
                fit["regularity"] = regularity
                fit["physically_preferred"] = physically_preferred
                fit["fit_window"] = fit_window

            profile_fits.extend(fits)
            all_fits.extend(fits)

        gamma_width_fit = fit_gamma_vs_width(profile_rows)
        gamma_width_fit["profile"] = name
        gamma_width_fit["family"] = family
        gamma_width_fit["regularity"] = regularity
        gamma_width_fit["physically_preferred"] = physically_preferred
        gamma_width_fit["fit_window"] = "global"
        gamma_width_fit["eps_min"] = np.nan
        gamma_width_fit["eps_max"] = np.nan

        profile_fits.append(gamma_width_fit)
        all_fits.append(gamma_width_fit)

        print_fits_table(name, profile_fits)

        if MAKE_PLOTS:
            plot_profile_scaling(name, profile_rows, profile_fits)

    save_results_csv(all_results, OUTPUT_RESULTS_CSV)
    save_fits_csv(all_fits, OUTPUT_FITS_CSV)

    if MAKE_PLOTS:
        plot_exponent_summary(all_fits)

    print_global_interpretation(all_fits)