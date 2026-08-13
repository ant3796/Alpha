import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path

# ============================================================
# COSMOGÉNESIS ALPHA
# PASO 8 - LEY DE ESCALA CERCA DE LA FRONTERA CRÍTICA
# ============================================================
#
# Objetivo:
#   Medir leyes de escala cerca del punto crítico/extremal:
#
#       k -> k_c^+
#
#   donde el modelo pasa de:
#
#       horizonless -> critical_extremal -> double_horizon
#
# Magnitudes a estudiar:
#
#   1. Anchura atrapada:
#
#       W = (r_+ - r_-) / r_s
#
#   2. Tasa de blueshift interna normalizada:
#
#       gamma_- / gamma_Schw
#
#   3. Profundidad del mínimo:
#
#       |f_min|
#
#   4. Separación de horizontes respecto al punto crítico:
#
#       r_- - r_c
#       r_+ - r_c
#
# Hipótesis esperada:
#
#   Cerca de un horizonte doble/extremal genérico:
#
#       f(r,k) ≈ A (k-k_c) + B (r-r_c)^2
#
#   Entonces:
#
#       r_+ - r_-        ∝ (k-k_c)^(1/2)
#       gamma_-          ∝ (k-k_c)^(1/2)
#       |f_min|          ∝ (k-k_c)
#
# Si los exponentes numéricos se acercan a:
#
#       p_width  ≈ 0.5
#       p_gamma  ≈ 0.5
#       p_fmin   ≈ 1.0
#
# entonces la transición causal del modelo alpha se comporta como
# una bifurcación extremal estándar de raíces dobles.
#
# Importante:
#   Este paso NO demuestra estabilidad dinámica completa.
#   Mide una ley de escala cinemática/geometría estática cerca
#   de la frontera crítica.
# ============================================================


# ============================================================
# CONSTANTES FÍSICAS
# ============================================================

G = 6.67430e-11
c = 299792458.0
M_sun = 1.98847e30

# Masa de referencia usada en los pasos anteriores.
M = 10.0 * M_sun


# ============================================================
# PARÁMETROS DEL CASO CRÍTICO PRINCIPAL
# ============================================================

Delta = 1.0
xi = 1.0

# Valor crítico aproximado obtenido en pasos anteriores.
# Este script lo refina automáticamente.
KCRIT_INITIAL = 26.819101

OUTPUT_CSV = Path("paso8_ley_escala_critica_resultados.csv")


# ============================================================
# FUNCIONES BASE DEL MODELO ALPHA
# ============================================================

def r_s(M: float) -> float:
    """
    Radio de Schwarzschild.

        r_s = 2GM/c^2

    Parámetros:
        M: masa [kg]

    Devuelve:
        r_s [m]
    """
    return 2.0 * G * M / c**2


def rho_mean(M: float, r: float) -> float:
    """
    Densidad media dentro de una esfera de radio r.

        rho = 3M/(4*pi*r^3)

    Parámetros:
        M: masa [kg]
        r: radio [m]

    Devuelve:
        rho [kg/m^3]
    """
    return 3.0 * M / (4.0 * np.pi * r**3)


def K_alpha(M: float, k: float) -> float:
    """
    Curvatura crítica alpha:

        K_alpha = (G^2/c^4) * rho_alpha^2
        rho_alpha = k * rho(r_s)

    Parámetros:
        M: masa [kg]
        k: parámetro adimensional de densidad crítica

    Devuelve:
        K_alpha [m^-4]
    """
    rs = r_s(M)
    rho_h = rho_mean(M, rs)
    rho_a = k * rho_h

    return (G**2 / c**4) * rho_a**2


def L_alpha(M: float, k: float) -> float:
    """
    Escala L_alpha definida por:

        x(r) = K_sch/K_alpha = (L_alpha/r)^6

    Parámetros:
        M: masa [kg]
        k: parámetro crítico

    Devuelve:
        L_alpha [m]
    """
    Ka = K_alpha(M, k)

    return (48.0 * G**2 * M**2 / (c**4 * Ka)) ** (1.0 / 6.0)


def Lambda_eff(M: float, k: float, xi: float) -> float:
    """
    Constante cosmológica efectiva del núcleo alpha:

        Lambda_eff = 6GM xi / (c^2 L_alpha^3)

    Parámetros:
        M: masa [kg]
        k: parámetro crítico
        xi: intensidad del núcleo regular

    Devuelve:
        Lambda_eff [m^-2]
    """
    La = L_alpha(M, k)

    return 6.0 * G * M * xi / (c**2 * La**3)


# ============================================================
# MODELO MADURO
# ============================================================

def smoothstep_c2(s):
    """
    Smoothstep quíntico C2:

        chi(s) = 6s^5 - 15s^4 + 10s^3

    Garantiza continuidad de la función, primera derivada y
    segunda derivada.
    """
    return 6.0 * s**5 - 15.0 * s**4 + 10.0 * s**3


def chi_delta_from_x(x, Delta: float):
    """
    Función de transición C2 por tramos:

        chi = 0                       si x <= 1
        chi = smoothstep_c2(s)         si 1 < x < 1 + Delta
        chi = 1                       si x >= 1 + Delta

    con:

        s = (x - 1)/Delta

    Parámetros:
        x: escalar o array
        Delta: anchura de transición

    Devuelve:
        chi(x)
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
        chi[mask_mid] = smoothstep_c2(s)

    if scalar_input:
        return float(chi[0])

    return chi


def x_ratio(M: float, r, k: float):
    """
    Cociente:

        x(r) = K_sch/K_alpha = (L_alpha/r)^6

    Parámetros:
        M: masa [kg]
        r: radio o array [m]
        k: parámetro crítico

    Devuelve:
        x(r)
    """
    La = L_alpha(M, k)
    r_arr = np.asarray(r, dtype=float)

    return (La / r_arr) ** 6


def mu_alpha(M: float, r, k: float, Delta: float, xi: float):
    """
    Perfil de masa efectiva:

        mu_alpha(x) = 1 - chi_delta(x) * [1 - xi*x^(-1/2)]

    Propiedades:
        - Exterior:
              x <= 1 -> chi = 0 -> mu = 1

        - Interior profundo:
              chi = 1 -> mu = xi*x^(-1/2)
              como x=(L/r)^6, entonces mu ~ xi*(r/L)^3

    Parámetros:
        M: masa [kg]
        r: radio o array [m]
        k: parámetro crítico
        Delta: anchura de transición
        xi: intensidad del núcleo

    Devuelve:
        mu_alpha(r)
    """
    r_arr = np.asarray(r, dtype=float)

    scalar_input = False
    if r_arr.ndim == 0:
        r_arr = r_arr.reshape(1)
        scalar_input = True

    x = x_ratio(M, r_arr, k)
    chi = chi_delta_from_x(x, Delta)

    mu = 1.0 - chi * (1.0 - xi * x**(-0.5))

    if scalar_input:
        return float(mu[0])

    return mu


def f_alpha(M: float, r, k: float, Delta: float, xi: float):
    """
    Función métrica alpha madura:

        f_alpha(r) = 1 - r_s * mu_alpha(r) / r

    Parámetros:
        M: masa [kg]
        r: radio o array [m]
        k: parámetro crítico
        Delta: anchura de transición
        xi: intensidad del núcleo

    Devuelve:
        f_alpha(r)
    """
    r_arr = np.asarray(r, dtype=float)

    scalar_input = False
    if r_arr.ndim == 0:
        r_arr = r_arr.reshape(1)
        scalar_input = True

    rs = r_s(M)
    mu = mu_alpha(M, r_arr, k, Delta, xi)

    f = 1.0 - rs * mu / r_arr

    if scalar_input:
        return float(f[0])

    return f


# ============================================================
# DERIVADAS NUMÉRICAS
# ============================================================

def derivative_5_point(func, x: float, h: float) -> float:
    """
    Primera derivada con stencil centrado de 5 puntos:

        f'(x) ≈ [-f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h)]/(12h)

    Parámetros:
        func: función escalar
        x: punto de evaluación
        h: paso

    Devuelve:
        f'(x)
    """
    return (
        -func(x + 2.0 * h)
        + 8.0 * func(x + h)
        - 8.0 * func(x - h)
        + func(x - 2.0 * h)
    ) / (12.0 * h)


def second_derivative_5_point(func, x: float, h: float) -> float:
    """
    Segunda derivada con stencil centrado de 5 puntos:

        f''(x) ≈ [-f(x+2h) + 16f(x+h) - 30f(x)
                 +16f(x-h) - f(x-2h)]/(12h^2)

    Parámetros:
        func: función escalar
        x: punto de evaluación
        h: paso

    Devuelve:
        f''(x)
    """
    return (
        -func(x + 2.0 * h)
        + 16.0 * func(x + h)
        - 30.0 * func(x)
        + 16.0 * func(x - h)
        - func(x - 2.0 * h)
    ) / (12.0 * h**2)


# ============================================================
# MINIMIZACIÓN 1D
# ============================================================

def golden_section_minimize(func, a: float, b: float, tol: float = 1e-10, max_iter: int = 300):
    """
    Minimización por sección áurea en un intervalo [a,b].

    Es robusta y no necesita scipy.

    Parámetros:
        func: función escalar a minimizar
        a: extremo izquierdo
        b: extremo derecho
        tol: tolerancia absoluta en x
        max_iter: máximo de iteraciones

    Devuelve:
        x_min, f_min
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


def find_minimum_f(M: float, k: float, Delta: float, xi: float):
    """
    Encuentra el mínimo relevante de f_alpha(r).

    Método:
        1. Malla mixta para localizar el valle.
        2. Refinamiento por sección áurea alrededor del mínimo.

    Devuelve:
        r_min [m]
        f_min
    """
    rs = r_s(M)
    La = L_alpha(M, k)

    r_lower = 1e-5 * rs
    r_upper = max(4.0 * rs, 3.0 * La)

    # Malla amplia, no exagerada. El refinamiento lo hace la sección áurea.
    r_log = np.logspace(np.log10(r_lower), np.log10(r_upper), 12000)
    r_lin_rs = np.linspace(0.4 * rs, 1.6 * rs, 18000)
    r_lin_La = np.linspace(0.4 * La, 1.6 * La, 18000)

    r_grid = np.unique(np.sort(np.concatenate([r_log, r_lin_rs, r_lin_La])))

    f_grid = f_alpha(M, r_grid, k, Delta, xi)

    idx = int(np.nanargmin(f_grid))

    # Construimos un intervalo local alrededor del mínimo detectado.
    i0 = max(0, idx - 20)
    i1 = min(len(r_grid) - 1, idx + 20)

    a = float(r_grid[i0])
    b = float(r_grid[i1])

    def f_scalar(r):
        return f_alpha(M, r, k, Delta, xi)

    r_min, f_min = golden_section_minimize(
        f_scalar,
        a,
        b,
        tol=1e-12 * rs,
        max_iter=300
    )

    return r_min, f_min


# ============================================================
# REFINAMIENTO DE k_crit
# ============================================================

def min_f_for_k(k: float) -> float:
    """
    Devuelve f_min(k) para Delta y xi globales.
    """
    _, fmin = find_minimum_f(M, k, Delta, xi)
    return fmin


def refine_kcrit(k_initial: float, rel_width: float = 5e-4, tol_k: float = 1e-12):
    """
    Refina kcrit resolviendo:

        min_r f_alpha(r,k) = 0

    mediante bisección en k.

    Parámetros:
        k_initial: estimación inicial
        rel_width: anchura relativa inicial del bracket
        tol_k: tolerancia absoluta en k

    Devuelve:
        kcrit refinado
        rcrit [m]
        fcrit
    """
    a = k_initial * (1.0 - rel_width)
    b = k_initial * (1.0 + rel_width)

    fa = min_f_for_k(a)
    fb = min_f_for_k(b)

    # Si el bracket inicial no encierra el cambio de signo, lo ampliamos.
    attempts = 0
    while fa * fb > 0.0 and attempts < 12:
        rel_width *= 2.0
        a = k_initial * (1.0 - rel_width)
        b = k_initial * (1.0 + rel_width)
        fa = min_f_for_k(a)
        fb = min_f_for_k(b)
        attempts += 1

    if fa * fb > 0.0:
        raise RuntimeError(
            "No se pudo encerrar kcrit. "
            "Prueba aumentando rel_width o revisando KCRIT_INITIAL."
        )

    left = a
    right = b
    f_left = fa
    f_right = fb

    for _ in range(100):
        mid = 0.5 * (left + right)
        f_mid = min_f_for_k(mid)

        if abs(f_mid) < 1e-13 or abs(right - left) < tol_k:
            kcrit = mid
            rcrit, fcrit = find_minimum_f(M, kcrit, Delta, xi)
            return kcrit, rcrit, fcrit

        if f_left * f_mid <= 0.0:
            right = mid
            f_right = f_mid
        else:
            left = mid
            f_left = f_mid

    kcrit = 0.5 * (left + right)
    rcrit, fcrit = find_minimum_f(M, kcrit, Delta, xi)

    return kcrit, rcrit, fcrit


# ============================================================
# RAÍCES / HORIZONTES CERCA DEL MÍNIMO
# ============================================================

def bisection_root(func, a: float, b: float, tol: float = 1e-12, max_iter: int = 300):
    """
    Raíz por bisección en intervalo con cambio de signo.

    Parámetros:
        func: función escalar
        a: extremo izquierdo
        b: extremo derecho
        tol: tolerancia absoluta
        max_iter: máximo de iteraciones

    Devuelve:
        raíz aproximada
    """
    fa = func(a)
    fb = func(b)

    if abs(fa) < 1e-15:
        return a

    if abs(fb) < 1e-15:
        return b

    if fa * fb > 0.0:
        raise ValueError("El intervalo no encierra raíz por cambio de signo.")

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


def find_two_horizons_from_minimum(M: float, k: float, Delta: float, xi: float, rmin: float, fmin: float):
    """
    Encuentra los dos horizontes alrededor del mínimo de f(r).

    Este método está optimizado para raíces que nacen cerca de una
    configuración extremal. En vez de depender de una malla global
    hiperfina, parte del mínimo y se mueve a izquierda/derecha hasta
    encontrar f>0.

    Parámetros:
        M: masa [kg]
        k: parámetro crítico
        Delta: anchura transición
        xi: intensidad núcleo
        rmin: posición del mínimo [m]
        fmin: valor mínimo de f

    Devuelve:
        r_minus, r_plus

    Si no hay doble horizonte, devuelve:
        np.nan, np.nan
    """
    rs = r_s(M)

    if fmin >= 0.0:
        return np.nan, np.nan

    def f_scalar(r):
        return f_alpha(M, r, k, Delta, xi)

    # Paso inicial muy pequeño respecto a r_s.
    step0 = 1e-10 * rs

    # --------------------------------------------------------
    # Buscar bracket izquierdo:
    #   f(rmin) < 0
    #   queremos encontrar a la izquierda un punto con f > 0
    # --------------------------------------------------------
    left_inner = rmin
    left_outer = rmin - step0

    step = step0
    max_expand = 300

    for _ in range(max_expand):
        if left_outer <= 1e-8 * rs:
            break

        f_outer = f_scalar(left_outer)

        if f_outer > 0.0:
            break

        step *= 1.5
        left_inner = left_outer
        left_outer = rmin - step

    if left_outer <= 0.0 or f_scalar(left_outer) <= 0.0:
        return np.nan, np.nan

    # La raíz izquierda está entre left_outer (>0) y rmin (<0).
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

    # --------------------------------------------------------
    # Buscar bracket derecho:
    #   f(rmin) < 0
    #   queremos encontrar a la derecha un punto con f > 0
    # --------------------------------------------------------
    right_inner = rmin
    right_outer = rmin + step0

    step = step0

    for _ in range(max_expand):
        f_outer = f_scalar(right_outer)

        if f_outer > 0.0:
            break

        step *= 1.5
        right_inner = right_outer
        right_outer = rmin + step

        if right_outer > 3.0 * rs:
            break

    if f_scalar(right_outer) <= 0.0:
        return np.nan, np.nan

    # La raíz derecha está entre rmin (<0) y right_outer (>0).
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
# DIAGNÓSTICO DE UN CASO SUPERCRÍTICO
# ============================================================

def schwarzschild_gamma(M: float) -> float:
    """
    Tasa temporal Schwarzschild:

        gamma_S = c/(2r_s)

    Devuelve:
        gamma_S [1/s]
    """
    rs = r_s(M)

    return c / (2.0 * rs)


def analyze_supercritical_case(k: float, kcrit: float, rcrit: float):
    """
    Analiza un valor supercrítico k > kcrit.

    Calcula:
        - eps = k/kcrit - 1
        - delta_k = k - kcrit
        - f_min
        - r_min
        - r_-
        - r_+
        - width = (r_+ - r_-)/r_s
        - gamma_- / gamma_Schw
        - gamma_+ / gamma_Schw
        - distancias de horizontes respecto a rcrit

    Devuelve:
        diccionario
    """
    rs = r_s(M)

    rmin, fmin = find_minimum_f(M, k, Delta, xi)

    r_minus, r_plus = find_two_horizons_from_minimum(
        M,
        k,
        Delta,
        xi,
        rmin,
        fmin
    )

    def f_scalar(r):
        return f_alpha(M, r, k, Delta, xi)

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

    result = {
        "k": float(k),
        "kcrit": float(kcrit),
        "eps": float(k / kcrit - 1.0),
        "delta_k": float(k - kcrit),
        "Delta": float(Delta),
        "xi": float(xi),
        "L_alpha_over_rs": float(L_alpha(M, k) / rs),
        "Lambda_eff": float(Lambda_eff(M, k, xi)),
        "r_min_over_rs": float(rmin / rs),
        "f_min": float(fmin),
        "abs_f_min": float(abs(fmin)),
        "rcrit_over_rs": float(rcrit / rs),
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

    return result


# ============================================================
# AJUSTE DE LEYES DE ESCALA
# ============================================================

def fit_power_law(x, y, label: str):
    """
    Ajusta una ley:

        y = C x^p

    usando:

        log10(y) = log10(C) + p log10(x)

    Parámetros:
        x: array positivo
        y: array positivo
        label: nombre de la magnitud

    Devuelve:
        diccionario con exponente, prefactor y R^2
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

    coeffs = np.polyfit(lx, ly, 1)

    p = coeffs[0]
    logC = coeffs[1]
    C = 10.0 ** logC

    ly_pred = p * lx + logC

    ss_res = np.sum((ly - ly_pred) ** 2)
    ss_tot = np.sum((ly - np.mean(ly)) ** 2)

    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return {
        "label": label,
        "p": float(p),
        "C": float(C),
        "r2": float(r2),
        "n": int(len(x)),
    }


def perform_scaling_fits(results):
    """
    Realiza ajustes de escala usando eps = k/kcrit - 1.

    Magnitudes:
        - width_over_rs
        - gamma_minus_over_schw
        - abs_f_min

    Devuelve:
        lista de diccionarios de ajuste
    """
    eps = np.array([row["eps"] for row in results], dtype=float)
    width = np.array([row["width_over_rs"] for row in results], dtype=float)
    gamma_minus = np.array([row["gamma_minus_over_schw"] for row in results], dtype=float)
    abs_fmin = np.array([row["abs_f_min"] for row in results], dtype=float)

    # Evitamos eps demasiado extremo si hubiese ruido numérico.
    # Por defecto dejamos que entre todo lo finito positivo.
    fits = [
        fit_power_law(eps, width, "width_over_rs"),
        fit_power_law(eps, gamma_minus, "gamma_minus_over_schw"),
        fit_power_law(eps, abs_fmin, "abs_f_min"),
    ]

    return fits


def perform_windowed_scaling_fits(results, eps_min: float, eps_max: float):
    """
    Realiza ajustes solo en una ventana de eps.

    Esto permite ver si los exponentes cambian al alejarnos del crítico.

    Parámetros:
        results: lista de resultados
        eps_min: límite inferior
        eps_max: límite superior

    Devuelve:
        lista de ajustes
    """
    subset = [
        row for row in results
        if np.isfinite(row["eps"]) and eps_min <= row["eps"] <= eps_max
    ]

    fits = perform_scaling_fits(subset)

    for fit in fits:
        fit["eps_min"] = eps_min
        fit["eps_max"] = eps_max

    return fits


# ============================================================
# GUARDADO CSV
# ============================================================

def save_results_csv(results, filename: Path):
    """
    Guarda resultados numéricos en CSV.
    """
    fieldnames = [
        "k",
        "kcrit",
        "eps",
        "delta_k",
        "Delta",
        "xi",
        "L_alpha_over_rs",
        "Lambda_eff",
        "rcrit_over_rs",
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
    Guarda ajustes de ley de potencia en CSV.
    """
    fieldnames = [
        "label",
        "p",
        "C",
        "r2",
        "n",
        "eps_min",
        "eps_max",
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

def plot_scaling(results, fits):
    """
    Grafica las leyes de escala principales en log-log.
    """
    eps = np.array([row["eps"] for row in results], dtype=float)
    width = np.array([row["width_over_rs"] for row in results], dtype=float)
    gamma_minus = np.array([row["gamma_minus_over_schw"] for row in results], dtype=float)
    abs_fmin = np.array([row["abs_f_min"] for row in results], dtype=float)

    data_map = {
        "width_over_rs": (width, r"$(r_+-r_-)/r_s$"),
        "gamma_minus_over_schw": (gamma_minus, r"$\gamma_-/\gamma_{\rm Schw}$"),
        "abs_f_min": (abs_fmin, r"$|f_{\min}|$"),
    }

    for fit in fits:
        label = fit["label"]
        p = fit["p"]
        C = fit["C"]
        r2 = fit["r2"]

        y, ylabel = data_map[label]

        mask = (
            np.isfinite(eps)
            & np.isfinite(y)
            & (eps > 0.0)
            & (y > 0.0)
        )

        x_plot = eps[mask]
        y_plot = y[mask]

        if len(x_plot) < 3:
            continue

        x_line = np.logspace(
            np.log10(np.min(x_plot)),
            np.log10(np.max(x_plot)),
            300
        )

        y_line = C * x_line ** p

        plt.figure(figsize=(10, 6))
        plt.loglog(x_plot, y_plot, "o", label="datos")
        plt.loglog(
            x_line,
            y_line,
            "--",
            label=rf"ajuste: $p={p:.4f}$, $R^2={r2:.5f}$"
        )

        if label in ["width_over_rs", "gamma_minus_over_schw"]:
            # Referencia visual con pendiente 1/2.
            ref_x = x_line
            ref_y = y_line[0] * (ref_x / ref_x[0]) ** 0.5
            plt.loglog(ref_x, ref_y, ":", label=r"referencia $p=1/2$")

        if label == "abs_f_min":
            # Referencia visual con pendiente 1.
            ref_x = x_line
            ref_y = y_line[0] * (ref_x / ref_x[0]) ** 1.0
            plt.loglog(ref_x, ref_y, ":", label=r"referencia $p=1$")

        plt.xlabel(r"$\epsilon = k/k_c - 1$")
        plt.ylabel(ylabel)
        plt.title(rf"Ley de escala crítica: {label}")
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()


def plot_horizon_splitting(results):
    """
    Grafica la separación de r_- y r_+ respecto a rcrit.
    """
    eps = np.array([row["eps"] for row in results], dtype=float)
    dr_minus = np.array([abs(row["rminus_minus_rcrit_over_rs"]) for row in results], dtype=float)
    dr_plus = np.array([abs(row["rplus_minus_rcrit_over_rs"]) for row in results], dtype=float)

    mask_minus = (
        np.isfinite(eps)
        & np.isfinite(dr_minus)
        & (eps > 0.0)
        & (dr_minus > 0.0)
    )

    mask_plus = (
        np.isfinite(eps)
        & np.isfinite(dr_plus)
        & (eps > 0.0)
        & (dr_plus > 0.0)
    )

    plt.figure(figsize=(10, 6))

    if np.any(mask_minus):
        plt.loglog(eps[mask_minus], dr_minus[mask_minus], "o", label=r"$|r_- - r_c|/r_s$")

    if np.any(mask_plus):
        plt.loglog(eps[mask_plus], dr_plus[mask_plus], "s", label=r"$|r_+ - r_c|/r_s$")

    plt.xlabel(r"$\epsilon = k/k_c - 1$")
    plt.ylabel("separación normalizada")
    plt.title("Apertura simétrica/asimétrica de los horizontes")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_width_vs_gamma(results):
    """
    Grafica gamma_- frente a la anchura atrapada.

    Si ambas escalan como sqrt(eps), entonces deberíamos ver una
    relación aproximadamente lineal:

        gamma_- ∝ width
    """
    width = np.array([row["width_over_rs"] for row in results], dtype=float)
    gamma_minus = np.array([row["gamma_minus_over_schw"] for row in results], dtype=float)

    mask = (
        np.isfinite(width)
        & np.isfinite(gamma_minus)
        & (width > 0.0)
        & (gamma_minus > 0.0)
    )

    if np.sum(mask) < 3:
        print("No hay suficientes puntos para graficar gamma vs width.")
        return

    x = width[mask]
    y = gamma_minus[mask]

    fit = fit_power_law(x, y, "gamma_vs_width")

    x_line = np.logspace(np.log10(np.min(x)), np.log10(np.max(x)), 300)
    y_line = fit["C"] * x_line ** fit["p"]

    plt.figure(figsize=(10, 6))
    plt.loglog(x, y, "o", label="datos")
    plt.loglog(
        x_line,
        y_line,
        "--",
        label=rf"ajuste: $p={fit['p']:.4f}$, $R^2={fit['r2']:.5f}$"
    )
    plt.xlabel(r"$(r_+-r_-)/r_s$")
    plt.ylabel(r"$\gamma_-/\gamma_{\rm Schw}$")
    plt.title(r"Relación entre blueshift interno y anchura atrapada")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

    return fit


# ============================================================
# REPORTES
# ============================================================

def print_header(kcrit, rcrit, fcrit):
    """
    Imprime cabecera del Paso 8.
    """
    rs = r_s(M)

    print("\n============================================================")
    print("COSMOGÉNESIS ALPHA - PASO 8")
    print("LEY DE ESCALA CERCA DE LA FRONTERA CRÍTICA")
    print("============================================================")
    print(f"M/M_sun                  = {M / M_sun:.6f}")
    print(f"r_s                      = {rs:.12e} m")
    print(f"Delta                    = {Delta:.12e}")
    print(f"xi                       = {xi:.12e}")
    print("------------------------------------------------------------")
    print(f"kcrit inicial             = {KCRIT_INITIAL:.12e}")
    print(f"kcrit refinado            = {kcrit:.12e}")
    print(f"rcrit/r_s                 = {rcrit / rs:.12e}")
    print(f"fcrit                     = {fcrit:.12e}")
    print(f"L_alpha(kcrit)/r_s        = {L_alpha(M, kcrit) / rs:.12e}")
    print(f"Lambda_eff(kcrit)         = {Lambda_eff(M, kcrit, xi):.12e} m^-2")
    print("============================================================\n")


def print_results_table(results):
    """
    Imprime tabla compacta de resultados.
    """
    print("\n============================================================")
    print("RESULTADOS SUPERCRÍTICOS")
    print("============================================================")
    print(
        f"{'eps':>12s} | "
        f"{'fmin':>12s} | "
        f"{'width/rs':>12s} | "
        f"{'gamma-/Schw':>14s} | "
        f"{'r-/rs':>12s} | "
        f"{'r+/rs':>12s}"
    )
    print("-" * 88)

    for row in results:
        print(
            f"{row['eps']:12.3e} | "
            f"{row['f_min']:12.3e} | "
            f"{row['width_over_rs']:12.3e} | "
            f"{row['gamma_minus_over_schw']:14.3e} | "
            f"{row['r_minus_over_rs']:12.9f} | "
            f"{row['r_plus_over_rs']:12.9f}"
        )

    print("============================================================\n")


def print_fits(fits, title="AJUSTES DE LEY DE POTENCIA"):
    """
    Imprime ajustes.
    """
    print("\n============================================================")
    print(title)
    print("============================================================")
    print(
        f"{'magnitud':28s} | "
        f"{'p':>10s} | "
        f"{'C':>14s} | "
        f"{'R^2':>10s} | "
        f"{'N':>4s}"
    )
    print("-" * 80)

    for fit in fits:
        print(
            f"{fit['label']:28s} | "
            f"{fit['p']:10.6f} | "
            f"{fit['C']:14.6e} | "
            f"{fit['r2']:10.6f} | "
            f"{fit['n']:4d}"
        )

    print("============================================================\n")


def print_interpretation(fits):
    """
    Imprime interpretación automática básica de los exponentes.
    """
    fit_map = {fit["label"]: fit for fit in fits}

    p_width = fit_map.get("width_over_rs", {}).get("p", np.nan)
    p_gamma = fit_map.get("gamma_minus_over_schw", {}).get("p", np.nan)
    p_fmin = fit_map.get("abs_f_min", {}).get("p", np.nan)

    print("\n============================================================")
    print("LECTURA FÍSICA DEL PASO 8")
    print("============================================================")

    print("Predicción esperada para una raíz doble genérica:")
    print("    width        ~ eps^(1/2)")
    print("    gamma_-      ~ eps^(1/2)")
    print("    |f_min|      ~ eps^(1)")
    print("------------------------------------------------------------")
    print(f"Exponente width        = {p_width:.6f}")
    print(f"Exponente gamma_-      = {p_gamma:.6f}")
    print(f"Exponente |f_min|      = {p_fmin:.6f}")
    print("------------------------------------------------------------")

    width_ok = np.isfinite(p_width) and abs(p_width - 0.5) < 0.10
    gamma_ok = np.isfinite(p_gamma) and abs(p_gamma - 0.5) < 0.10
    fmin_ok = np.isfinite(p_fmin) and abs(p_fmin - 1.0) < 0.10

    if width_ok and gamma_ok and fmin_ok:
        print("Resultado: compatible con una bifurcación extremal limpia.")
        print("Lectura: los horizontes se abren con ley de raíz cuadrada")
        print("y la tasa de blueshift interna se suprime críticamente.")
    elif width_ok and fmin_ok:
        print("Resultado: la apertura de horizontes parece crítica,")
        print("pero gamma_- necesita revisión fina o más resolución numérica.")
    else:
        print("Resultado: no concluyente.")
        print("Puede requerir refinar kcrit, usar eps más pequeños")
        print("o mejorar la búsqueda de raíces cerca del mínimo.")

    print("------------------------------------------------------------")
    print("Advertencia:")
    print("Esto NO demuestra estabilidad dinámica completa.")
    print("Sí demostraría una ley de escala geométrica/cinemática")
    print("asociada a la frontera causal crítica del modelo alpha.")
    print("============================================================\n")


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

if __name__ == "__main__":

    # 1. Refinar kcrit.
    kcrit, rcrit, fcrit = refine_kcrit(
        KCRIT_INITIAL,
        rel_width=5e-4,
        tol_k=1e-12
    )

    print_header(kcrit, rcrit, fcrit)

    # 2. Valores supercríticos.
    #
    # Usamos eps logarítmicos. Evitamos eps absurdamente pequeños
    # si el ruido numérico domina. Puedes bajar hasta 1e-8 si quieres
    # hacer una prueba más agresiva.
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

    results = []

    print("\nAnalizando rama supercrítica k = kcrit*(1+eps)...\n")

    for eps in eps_values:
        k = kcrit * (1.0 + eps)

        row = analyze_supercritical_case(
            k=k,
            kcrit=kcrit,
            rcrit=rcrit
        )

        results.append(row)

        print(
            f"eps={eps:.3e} | "
            f"k={k:.12f} | "
            f"fmin={row['f_min']:+.3e} | "
            f"width={row['width_over_rs']:.3e} | "
            f"gamma-/Schw={row['gamma_minus_over_schw']:.3e}"
        )

    # 3. Guardar resultados.
    save_results_csv(results, OUTPUT_CSV)

    # 4. Tabla compacta.
    print_results_table(results)

    # 5. Ajustes globales.
    fits_global = perform_scaling_fits(results)
    print_fits(fits_global, title="AJUSTES GLOBALES DE LEY DE POTENCIA")

    # 6. Ajustes por ventanas.
    #
    # Ventana cercana:
    #   más fiel al régimen crítico, pero más sensible al ruido.
    #
    # Ventana media:
    #   suele ser la más estable numéricamente.
    #
    # Ventana amplia:
    #   muestra cuándo empieza a romperse el régimen crítico.
    window_fits = []

    windows = [
        (1e-6, 1e-3),
        (1e-5, 1e-2),
        (1e-4, 1e-1),
    ]

    for eps_min, eps_max in windows:
        fits = perform_windowed_scaling_fits(results, eps_min, eps_max)
        window_fits.extend(fits)

        print_fits(
            fits,
            title=f"AJUSTES EN VENTANA eps=[{eps_min:.0e}, {eps_max:.0e}]"
        )

    save_fits_csv(
        fits_global + window_fits,
        Path("paso8_ley_escala_critica_ajustes.csv")
    )

    # 7. Relación gamma vs width.
    gamma_width_fit = plot_width_vs_gamma(results)

    if gamma_width_fit is not None:
        print("\n============================================================")
        print("AJUSTE GAMMA VS WIDTH")
        print("============================================================")
        print(f"gamma_- ~ width^p")
        print(f"p      = {gamma_width_fit['p']:.6f}")
        print(f"C      = {gamma_width_fit['C']:.6e}")
        print(f"R^2    = {gamma_width_fit['r2']:.6f}")
        print("Si p≈1, entonces gamma_- y width escalan igual con eps.")
        print("============================================================\n")

    # 8. Gráficas.
    plot_scaling(results, fits_global)
    plot_horizon_splitting(results)
    plot_width_vs_gamma(results)

    # 9. Interpretación.
    print_interpretation(fits_global)