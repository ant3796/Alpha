import numpy as np
import matplotlib.pyplot as plt
import csv

# ============================================================
# COSMOGÉNESIS ALPHA
# PASO 7 - DIAGNÓSTICO DE MASS INFLATION
# ============================================================
#
# Objetivo:
#   Evaluar el riesgo cinemático de mass inflation asociado al
#   horizonte interno r_- del modelo alpha maduro.
#
# Contexto físico:
#   En agujeros negros regulares con doble horizonte suele aparecer
#   un horizonte interno tipo Cauchy. Ese horizonte puede producir
#   una amplificación exponencial de perturbaciones entrantes/salientes,
#   conocida como mass inflation.
#
#   Este script NO resuelve las ecuaciones perturbativas completas.
#   Hace un diagnóstico operativo usando la gravedad superficial interna.
#
# Magnitudes calculadas:
#
#   f_alpha(r)
#   raíces f_alpha(r)=0
#   r_-
#   r_+
#   f'(r_-)
#   kappa_geom_minus = |f'(r_-)|/2              [1/m]
#   gamma_minus      = c |f'(r_-)|/2            [1/s]
#   kappa_acc_minus  = c^2 |f'(r_-)|/2          [m/s^2]
#
#   La tasa gamma_minus controla una escala de blueshift:
#
#       A(v) ~ exp(gamma_minus * v)
#
#   donde v es un tiempo avanzado medido en segundos.
#
# Lectura:
#   - Sin horizonte interno:
#       no hay mass inflation estándar asociada a r_-.
#
#   - Horizonte interno con gamma_minus grande:
#       riesgo alto.
#
#   - Horizonte interno cuasi-extremal con gamma_minus pequeño:
#       riesgo reducido, al menos cinemáticamente.
#
# ============================================================


# ============================================================
# CONSTANTES FÍSICAS
# ============================================================

G = 6.67430e-11
c = 299792458.0
M_sun = 1.98847e30

M = 10.0 * M_sun


# ============================================================
# PARÁMETROS BASE DEL MODELO
# ============================================================

Delta_base = 1.0
xi_base = 1.0

# Valor crítico encontrado en pasos previos para Delta=1, xi=1.
# Si luego refinamos más, lo actualizamos.
kcrit_base = 26.819101

# Caso base usado durante el proyecto.
k_base = 30.0


# ============================================================
# FUNCIONES BASE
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

        rho = 3M / (4 pi r^3)

    Parámetros:
        M: masa [kg]
        r: radio [m]

    Devuelve:
        rho [kg/m^3]
    """
    return 3.0 * M / (4.0 * np.pi * r**3)


def K_alpha(M: float, k: float) -> float:
    """
    Curvatura crítica alpha.

        K_alpha = (G^2/c^4) rho_alpha^2
        rho_alpha = k rho(r_s)

    Parámetros:
        M: masa [kg]
        k: factor adimensional de densidad crítica

    Devuelve:
        K_alpha [m^-4]
    """
    rs = r_s(M)
    rho_h = rho_mean(M, rs)
    rho_a = k * rho_h

    return (G**2 / c**4) * rho_a**2


def L_alpha(M: float, k: float) -> float:
    """
    Escala L_alpha definida mediante:

        x(r) = K_sch/K_alpha = (L_alpha/r)^6

    Parámetros:
        M: masa [kg]
        k: factor crítico

    Devuelve:
        L_alpha [m]
    """
    Ka = K_alpha(M, k)

    return (48.0 * G**2 * M**2 / (c**4 * Ka)) ** (1.0 / 6.0)


def Lambda_eff(M: float, k: float, xi: float) -> float:
    """
    Constante cosmológica efectiva del núcleo de Sitter alpha.

        Lambda_eff = 6GM xi / (c^2 L_alpha^3)

    Parámetros:
        M: masa [kg]
        k: factor crítico
        xi: intensidad del núcleo regular

    Devuelve:
        Lambda_eff [m^-2]
    """
    La = L_alpha(M, k)

    return 6.0 * G * M * xi / (c**2 * La**3)


# ============================================================
# MODELO ALPHA MADURO
# ============================================================

def smoothstep_c2(s):
    """
    Smoothstep quíntico C2:

        chi(s) = 6s^5 - 15s^4 + 10s^3

    Esta función garantiza continuidad hasta segunda derivada.
    """
    return 6.0 * s**5 - 15.0 * s**4 + 10.0 * s**3


def chi_delta_from_x(x, Delta: float):
    """
    Función de transición C2 por tramos.

        chi = 0                       si x <= 1
        chi = smoothstep_c2(s)         si 1 < x < 1 + Delta
        chi = 1                       si x >= 1 + Delta

    con:

        s = (x - 1)/Delta

    Parámetros:
        x: valor o array de x = K/K_alpha
        Delta: anchura de transición

    Devuelve:
        chi(x)
    """
    x = np.asarray(x, dtype=float)

    scalar_input = False
    if x.ndim == 0:
        x = x.reshape(1)
        scalar_input = True

    chi = np.zeros_like(x)

    mask_mid = (x > 1.0) & (x < 1.0 + Delta)
    mask_high = x >= 1.0 + Delta

    chi[mask_high] = 1.0

    if np.any(mask_mid):
        s = (x[mask_mid] - 1.0) / Delta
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
        k: factor crítico

    Devuelve:
        x(r)
    """
    La = L_alpha(M, k)
    r = np.asarray(r, dtype=float)

    return (La / r) ** 6


def mu_alpha(M: float, r, k: float, Delta: float, xi: float):
    """
    Perfil de masa efectiva regularizada.

        mu_alpha(x) = 1 - chi_delta(x) [1 - xi x^(-1/2)]

    Propiedades:
        - Exterior:
            x <= 1 -> chi = 0 -> mu = 1

        - Interior profundo:
            chi = 1 -> mu = xi x^(-1/2)
            como x=(L/r)^6, entonces mu ~ xi (r/L)^3

    Parámetros:
        M: masa [kg]
        r: radio o array [m]
        k: factor crítico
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

        f_alpha(r) = 1 - r_s mu_alpha(r)/r

    Parámetros:
        M: masa [kg]
        r: radio o array [m]
        k: factor crítico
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

def derivative_5_point(func, x: float, h: float):
    """
    Derivada primera mediante fórmula centrada de 5 puntos.

        f'(x) ≈ [-f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h)] / (12h)

    Parámetros:
        func: función escalar
        x: punto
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


def second_derivative_5_point(func, x: float, h: float):
    """
    Derivada segunda mediante fórmula centrada de 5 puntos.

        f''(x) ≈ [-f(x+2h) + 16f(x+h) - 30f(x)
                 +16f(x-h) - f(x-2h)] / (12h^2)

    Parámetros:
        func: función escalar
        x: punto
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
# BÚSQUEDA DE HORIZONTES
# ============================================================

def bisection_root(func, a: float, b: float, tol: float = 1e-13, max_iter: int = 300):
    """
    Encuentra una raíz por bisección en [a,b], siempre que exista
    cambio de signo.

    Parámetros:
        func: función escalar
        a: extremo izquierdo
        b: extremo derecho
        tol: tolerancia
        max_iter: iteraciones máximas

    Devuelve:
        raíz aproximada
    """
    fa = func(a)
    fb = func(b)

    if abs(fa) < tol:
        return a

    if abs(fb) < tol:
        return b

    if fa * fb > 0.0:
        raise ValueError("El intervalo no encierra una raíz con cambio de signo.")

    left = a
    right = b

    for _ in range(max_iter):
        mid = 0.5 * (left + right)
        fm = func(mid)

        if abs(fm) < tol or abs(right - left) < tol:
            return mid

        if fa * fm <= 0.0:
            right = mid
            fb = fm
        else:
            left = mid
            fa = fm

    return 0.5 * (left + right)


def find_horizons(M: float, k: float, Delta: float, xi: float):
    """
    Busca horizontes reales f_alpha(r)=0.

    Usa una malla mixta:
        - logarítmica para el centro;
        - lineal densa cerca de r_s y L_alpha.

    Parámetros:
        M: masa [kg]
        k: factor crítico
        Delta: anchura transición
        xi: intensidad núcleo

    Devuelve:
        lista de raíces ordenadas
    """
    rs = r_s(M)
    La = L_alpha(M, k)

    r_min = 1e-6 * rs
    r_max = max(3.0 * rs, 2.5 * La)

    r_log = np.logspace(np.log10(r_min), np.log10(r_max), 25000)
    r_lin_rs = np.linspace(0.4 * rs, 1.4 * rs, 35000)
    r_lin_La = np.linspace(0.4 * La, 1.4 * La, 35000)

    r_grid = np.unique(
        np.sort(
            np.concatenate(
                [
                    r_log,
                    r_lin_rs,
                    r_lin_La,
                ]
            )
        )
    )

    f_grid = f_alpha(M, r_grid, k, Delta, xi)

    roots = []

    def f_scalar(r):
        return f_alpha(M, r, k, Delta, xi)

    for i in range(len(r_grid) - 1):
        f1 = f_grid[i]
        f2 = f_grid[i + 1]

        if not np.isfinite(f1) or not np.isfinite(f2):
            continue

        if f1 == 0.0:
            roots.append(r_grid[i])

        if f1 * f2 < 0.0:
            try:
                root = bisection_root(f_scalar, r_grid[i], r_grid[i + 1])
                roots.append(root)
            except Exception:
                pass

    # Añadimos r_s explícitamente si por construcción cae en cero.
    rs_value = f_scalar(rs)
    if abs(rs_value) < 1e-10:
        roots.append(rs)

    roots = sorted(roots)

    # Limpieza de duplicados.
    clean_roots = []

    for root in roots:
        if not clean_roots:
            clean_roots.append(root)
        else:
            if abs(root - clean_roots[-1]) > 1e-6 * rs:
                clean_roots.append(root)

    return clean_roots


# ============================================================
# MÍNIMO DE f(r)
# ============================================================

def find_minimum_f(M: float, k: float, Delta: float, xi: float):
    """
    Encuentra aproximadamente el mínimo global relevante de f_alpha(r).

    Esto sirve para detectar:
        - rama horizonless: f_min > 0
        - crítica:          f_min ≈ 0
        - doble horizonte:  f_min < 0

    Parámetros:
        M: masa [kg]
        k: factor crítico
        Delta: anchura transición
        xi: intensidad núcleo

    Devuelve:
        r_min, f_min
    """
    rs = r_s(M)
    La = L_alpha(M, k)

    r_lower = 1e-5 * rs
    r_upper = max(4.0 * rs, 3.0 * La)

    r_log = np.logspace(np.log10(r_lower), np.log10(r_upper), 30000)
    r_lin_rs = np.linspace(0.4 * rs, 1.6 * rs, 40000)
    r_lin_La = np.linspace(0.4 * La, 1.6 * La, 40000)

    r_grid = np.unique(
        np.sort(
            np.concatenate(
                [
                    r_log,
                    r_lin_rs,
                    r_lin_La,
                ]
            )
        )
    )

    f_grid = f_alpha(M, r_grid, k, Delta, xi)

    idx = np.nanargmin(f_grid)

    # Refinamiento local alrededor del índice de mínimo.
    i0 = max(0, idx - 30)
    i1 = min(len(r_grid) - 1, idx + 30)

    a = r_grid[i0]
    b = r_grid[i1]

    r_refined = np.linspace(a, b, 30000)
    f_refined = f_alpha(M, r_refined, k, Delta, xi)

    idx2 = np.nanargmin(f_refined)

    return r_refined[idx2], f_refined[idx2]


# ============================================================
# DIAGNÓSTICO DE MASS INFLATION
# ============================================================

def schwarzschild_gamma(M: float):
    """
    Tasa temporal asociada al horizonte de Schwarzschild.

    Para Schwarzschild:

        f(r) = 1 - r_s/r
        f'(r_s) = 1/r_s

    Definimos:

        gamma_S = c |f'(r_s)|/2 = c/(2r_s)

    Unidades:
        [1/s]

    Devuelve:
        gamma_S [s^-1]
    """
    rs = r_s(M)
    return c / (2.0 * rs)


def horizon_diagnostics(M: float, k: float, Delta: float, xi: float):
    """
    Calcula diagnóstico completo para un conjunto de parámetros.

    Devuelve:
        diccionario con estado causal y magnitudes de mass inflation.
    """
    rs = r_s(M)
    La = L_alpha(M, k)
    Lam = Lambda_eff(M, k, xi)

    horizons = find_horizons(M, k, Delta, xi)
    rmin, fmin = find_minimum_f(M, k, Delta, xi)

    def f_scalar(r):
        return f_alpha(M, r, k, Delta, xi)

    h_der = 1e-6 * rs

    fpp_min = second_derivative_5_point(f_scalar, rmin, h_der)

    gamma_s = schwarzschild_gamma(M)

    result = {
        "k": k,
        "Delta": Delta,
        "xi": xi,
        "L_alpha_over_rs": La / rs,
        "Lambda_eff": Lam,
        "num_horizons": len(horizons),
        "r_min_over_rs": rmin / rs,
        "f_min": fmin,
        "fpp_min": fpp_min,
        "state": "undetermined",
        "r_minus_over_rs": np.nan,
        "r_plus_over_rs": np.nan,
        "width_over_rs": np.nan,
        "fp_minus": np.nan,
        "fp_plus": np.nan,
        "kappa_geom_minus": np.nan,
        "kappa_geom_plus": np.nan,
        "gamma_minus": np.nan,
        "gamma_plus": np.nan,
        "kappa_acc_minus": np.nan,
        "kappa_acc_plus": np.nan,
        "gamma_minus_over_schw": np.nan,
        "gamma_plus_over_schw": np.nan,
        "tau_mi_seconds": np.nan,
        "tau_mi_over_rs_c": np.nan,
    }

    # Clasificación causal robusta basada en f_min.
    tol_f = 1e-8

    if fmin > tol_f:
        result["state"] = "horizonless"
    elif abs(fmin) <= tol_f and fpp_min > 0.0:
        result["state"] = "critical_extremal"
    elif fmin < -tol_f:
        result["state"] = "double_horizon"
    else:
        result["state"] = "ambiguous"

    if len(horizons) >= 2:
        r_minus = horizons[0]
        r_plus = horizons[-1]

        fp_minus = derivative_5_point(f_scalar, r_minus, h_der)
        fp_plus = derivative_5_point(f_scalar, r_plus, h_der)

        kappa_geom_minus = 0.5 * abs(fp_minus)
        kappa_geom_plus = 0.5 * abs(fp_plus)

        gamma_minus = c * kappa_geom_minus
        gamma_plus = c * kappa_geom_plus

        kappa_acc_minus = c**2 * kappa_geom_minus
        kappa_acc_plus = c**2 * kappa_geom_plus

        result["r_minus_over_rs"] = r_minus / rs
        result["r_plus_over_rs"] = r_plus / rs
        result["width_over_rs"] = (r_plus - r_minus) / rs

        result["fp_minus"] = fp_minus
        result["fp_plus"] = fp_plus

        result["kappa_geom_minus"] = kappa_geom_minus
        result["kappa_geom_plus"] = kappa_geom_plus

        result["gamma_minus"] = gamma_minus
        result["gamma_plus"] = gamma_plus

        result["kappa_acc_minus"] = kappa_acc_minus
        result["kappa_acc_plus"] = kappa_acc_plus

        result["gamma_minus_over_schw"] = gamma_minus / gamma_s
        result["gamma_plus_over_schw"] = gamma_plus / gamma_s

        if gamma_minus > 0.0:
            tau_mi = 1.0 / gamma_minus
            result["tau_mi_seconds"] = tau_mi
            result["tau_mi_over_rs_c"] = tau_mi / (rs / c)

    elif result["state"] == "critical_extremal":
        # En una raíz doble exacta, puede no haber cambio de signo y el detector
        # de horizontes puede no encontrar dos raíces. Usamos r_min como horizonte
        # crítico candidato.
        fp_crit = derivative_5_point(f_scalar, rmin, h_der)

        kappa_geom = 0.5 * abs(fp_crit)
        gamma = c * kappa_geom
        kappa_acc = c**2 * kappa_geom

        result["r_minus_over_rs"] = rmin / rs
        result["r_plus_over_rs"] = rmin / rs
        result["width_over_rs"] = 0.0

        result["fp_minus"] = fp_crit
        result["fp_plus"] = fp_crit

        result["kappa_geom_minus"] = kappa_geom
        result["kappa_geom_plus"] = kappa_geom

        result["gamma_minus"] = gamma
        result["gamma_plus"] = gamma

        result["kappa_acc_minus"] = kappa_acc
        result["kappa_acc_plus"] = kappa_acc

        result["gamma_minus_over_schw"] = gamma / gamma_s
        result["gamma_plus_over_schw"] = gamma / gamma_s

        if gamma > 0.0:
            tau_mi = 1.0 / gamma
            result["tau_mi_seconds"] = tau_mi
            result["tau_mi_over_rs_c"] = tau_mi / (rs / c)

    return result


def log10_amplification(gamma: float, time_seconds: float):
    """
    Calcula:

        log10 A = log10(exp(gamma t))
                = gamma t / ln(10)

    Usamos log10 para evitar overflow numérico.

    Parámetros:
        gamma: tasa [1/s]
        time_seconds: tiempo avanzado [s]

    Devuelve:
        log10(A)
    """
    if not np.isfinite(gamma) or gamma <= 0.0:
        return np.nan

    return gamma * time_seconds / np.log(10.0)


# ============================================================
# REPORTES
# ============================================================

def print_single_case_report(k: float, Delta: float, xi: float, label: str):
    """
    Imprime un reporte detallado de un caso concreto.
    """
    rs = r_s(M)
    gamma_s = schwarzschild_gamma(M)

    result = horizon_diagnostics(M, k, Delta, xi)

    print("\n============================================================")
    print(f"COSMOGÉNESIS ALPHA - PASO 7")
    print(f"DIAGNÓSTICO MASS INFLATION: {label}")
    print("============================================================")
    print(f"M / M_sun                  = {M / M_sun:.6f}")
    print(f"k                          = {k:.12e}")
    print(f"Delta                      = {Delta:.12e}")
    print(f"xi                         = {xi:.12e}")
    print("------------------------------------------------------------")
    print(f"r_s                        = {rs:.12e} m")
    print(f"L_alpha/r_s                = {result['L_alpha_over_rs']:.12e}")
    print(f"Lambda_eff                 = {result['Lambda_eff']:.12e} m^-2")
    print("------------------------------------------------------------")
    print(f"estado causal              = {result['state']}")
    print(f"N horizontes detectados    = {result['num_horizons']}")
    print(f"r_min/r_s                  = {result['r_min_over_rs']:.12e}")
    print(f"f_min                      = {result['f_min']:.12e}")
    print(f"f''(r_min)                 = {result['fpp_min']:.12e} 1/m^2")
    print("------------------------------------------------------------")

    if result["state"] == "horizonless":
        print("No hay horizonte interno.")
        print("Diagnóstico: no aparece mass inflation estándar asociada a r_-.")

    elif result["state"] in ["critical_extremal", "double_horizon"]:

        print(f"r_-/r_s                    = {result['r_minus_over_rs']:.12e}")
        print(f"r_+/r_s                    = {result['r_plus_over_rs']:.12e}")
        print(f"anchura atrapada/r_s       = {result['width_over_rs']:.12e}")
        print("------------------------------------------------------------")
        print(f"f'(r_-)                    = {result['fp_minus']:.12e} 1/m")
        print(f"f'(r_+)                    = {result['fp_plus']:.12e} 1/m")
        print("------------------------------------------------------------")
        print(f"gamma_Schw                 = {gamma_s:.12e} 1/s")
        print(f"gamma_-                    = {result['gamma_minus']:.12e} 1/s")
        print(f"gamma_+                    = {result['gamma_plus']:.12e} 1/s")
        print(f"gamma_-/gamma_Schw         = {result['gamma_minus_over_schw']:.12e}")
        print(f"gamma_+/gamma_Schw         = {result['gamma_plus_over_schw']:.12e}")
        print("------------------------------------------------------------")
        print(f"kappa_acc_-                = {result['kappa_acc_minus']:.12e} m/s^2")
        print(f"kappa_acc_+                = {result['kappa_acc_plus']:.12e} m/s^2")
        print("------------------------------------------------------------")
        print(f"tau_MI = 1/gamma_-         = {result['tau_mi_seconds']:.12e} s")
        print(f"tau_MI / (r_s/c)           = {result['tau_mi_over_rs_c']:.12e}")

        times = [
            1.0 * rs / c,
            10.0 * rs / c,
            100.0 * rs / c,
            1e-3,
            1e-2,
            1.0,
        ]

        print("------------------------------------------------------------")
        print("AMPLIFICACIÓN FORMAL A ~ exp(gamma_- v)")
        print("Se imprime log10(A) para evitar overflow.")
        print("------------------------------------------------------------")

        for t in times:
            logA = log10_amplification(result["gamma_minus"], t)
            print(f"v = {t:.6e} s | log10(A) = {logA:.6e}")

    else:
        print("Caso ambiguo. Revisar tolerancias o refinar k.")

    print("============================================================\n")

    return result


# ============================================================
# BARRIDO CERCA DEL CRÍTICO
# ============================================================

def run_near_critical_sweep(
    kcrit: float,
    Delta: float,
    xi: float,
    eps_values=None,
):
    """
    Barre valores:

        k = kcrit * (1 + eps)

    para estudiar cómo cambia gamma_- al separarnos de la rama crítica.

    Parámetros:
        kcrit: valor crítico de k
        Delta: anchura transición
        xi: intensidad núcleo
        eps_values: array de epsilons

    Devuelve:
        lista de diccionarios de diagnóstico
    """
    if eps_values is None:
        eps_values = np.concatenate(
            [
                np.array([-5e-3, -2e-3, -1e-3, -5e-4, -1e-4]),
                np.array([0.0]),
                np.array([1e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1]),
            ]
        )

    results = []

    print("\n============================================================")
    print("BARRIDO CERCA DEL PUNTO CRÍTICO")
    print("============================================================")
    print(f"kcrit = {kcrit:.12e}")
    print(f"Delta = {Delta:.12e}")
    print(f"xi    = {xi:.12e}")
    print("------------------------------------------------------------")

    for eps in eps_values:
        k = kcrit * (1.0 + eps)
        result = horizon_diagnostics(M, k, Delta, xi)
        result["eps"] = eps
        result["k_over_kcrit"] = k / kcrit

        results.append(result)

        print(
            f"eps={eps:+.6e} | "
            f"k={k:.9f} | "
            f"estado={result['state']:18s} | "
            f"N_h={result['num_horizons']} | "
            f"fmin={result['f_min']:+.3e} | "
            f"r-/rs={result['r_minus_over_rs']:.9f} | "
            f"r+/rs={result['r_plus_over_rs']:.9f} | "
            f"width={result['width_over_rs']:.3e} | "
            f"gamma-/Schw={result['gamma_minus_over_schw']:.3e}"
        )

    print("============================================================\n")

    return results


# ============================================================
# GUARDADO CSV
# ============================================================

def save_results_csv(results, filename="paso7_mass_inflation_resultados.csv"):
    """
    Guarda los resultados del barrido en CSV.
    """
    if not results:
        print("No hay resultados que guardar.")
        return

    fieldnames = [
        "eps",
        "k_over_kcrit",
        "k",
        "Delta",
        "xi",
        "L_alpha_over_rs",
        "Lambda_eff",
        "state",
        "num_horizons",
        "r_min_over_rs",
        "f_min",
        "fpp_min",
        "r_minus_over_rs",
        "r_plus_over_rs",
        "width_over_rs",
        "fp_minus",
        "fp_plus",
        "kappa_geom_minus",
        "kappa_geom_plus",
        "gamma_minus",
        "gamma_plus",
        "kappa_acc_minus",
        "kappa_acc_plus",
        "gamma_minus_over_schw",
        "gamma_plus_over_schw",
        "tau_mi_seconds",
        "tau_mi_over_rs_c",
    ]

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in results:
            safe_row = {}

            for key in fieldnames:
                safe_row[key] = row.get(key, np.nan)

            writer.writerow(safe_row)

    print(f"Resultados guardados en: {filename}")


# ============================================================
# GRÁFICAS
# ============================================================

def plot_gamma_near_critical(results):
    """
    Dibuja gamma_-/gamma_Schw frente a k/kcrit.
    """
    x = []
    y = []

    for row in results:
        if np.isfinite(row["gamma_minus_over_schw"]):
            x.append(row["k_over_kcrit"])
            y.append(row["gamma_minus_over_schw"])

    if len(x) == 0:
        print("No hay datos finitos para gamma_minus_over_schw.")
        return

    x = np.array(x)
    y = np.array(y)

    plt.figure(figsize=(10, 6))
    plt.plot(x, y, marker="o")
    plt.axvline(1.0, linestyle="--", label=r"$k/k_{\rm crit}=1$")
    plt.xlabel(r"$k/k_{\rm crit}$")
    plt.ylabel(r"$\gamma_- / \gamma_{\rm Schw}$")
    plt.title("Riesgo cinemático de mass inflation cerca del crítico")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_log_gamma_near_critical(results):
    """
    Dibuja log10(gamma_-/gamma_Schw) frente a k/kcrit.
    """
    x = []
    y = []

    for row in results:
        value = row["gamma_minus_over_schw"]

        if np.isfinite(value) and value > 0.0:
            x.append(row["k_over_kcrit"])
            y.append(np.log10(value))

    if len(x) == 0:
        print("No hay datos finitos positivos para log gamma.")
        return

    x = np.array(x)
    y = np.array(y)

    plt.figure(figsize=(10, 6))
    plt.plot(x, y, marker="o")
    plt.axvline(1.0, linestyle="--", label=r"$k/k_{\rm crit}=1$")
    plt.axhline(0.0, linestyle=":", label=r"$\gamma_-=\gamma_{\rm Schw}$")
    plt.xlabel(r"$k/k_{\rm crit}$")
    plt.ylabel(r"$\log_{10}(\gamma_- / \gamma_{\rm Schw})$")
    plt.title("Escala logarítmica del riesgo de mass inflation")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_trapped_width_near_critical(results):
    """
    Dibuja la anchura de la región atrapada frente a k/kcrit.
    """
    x = []
    y = []

    for row in results:
        if np.isfinite(row["width_over_rs"]):
            x.append(row["k_over_kcrit"])
            y.append(row["width_over_rs"])

    if len(x) == 0:
        print("No hay datos finitos para anchura atrapada.")
        return

    x = np.array(x)
    y = np.array(y)

    plt.figure(figsize=(10, 6))
    plt.plot(x, y, marker="o")
    plt.axvline(1.0, linestyle="--", label=r"$k/k_{\rm crit}=1$")
    plt.xlabel(r"$k/k_{\rm crit}$")
    plt.ylabel(r"$(r_+ - r_-)/r_s$")
    plt.title("Apertura de la región atrapada desde el punto crítico")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_horizon_positions_near_critical(results):
    """
    Dibuja r_-/r_s y r_+/r_s frente a k/kcrit.
    """
    x = []
    rminus = []
    rplus = []

    for row in results:
        if np.isfinite(row["r_minus_over_rs"]) and np.isfinite(row["r_plus_over_rs"]):
            x.append(row["k_over_kcrit"])
            rminus.append(row["r_minus_over_rs"])
            rplus.append(row["r_plus_over_rs"])

    if len(x) == 0:
        print("No hay datos finitos para posiciones de horizontes.")
        return

    x = np.array(x)
    rminus = np.array(rminus)
    rplus = np.array(rplus)

    plt.figure(figsize=(10, 6))
    plt.plot(x, rminus, marker="o", label=r"$r_-/r_s$")
    plt.plot(x, rplus, marker="s", label=r"$r_+/r_s$")
    plt.axvline(1.0, linestyle="--", label=r"$k/k_{\rm crit}=1$")
    plt.xlabel(r"$k/k_{\rm crit}$")
    plt.ylabel("posición normalizada")
    plt.title("Separación de horizontes cerca del crítico")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_log_amplification_curves(results):
    """
    Dibuja log10(A) = gamma_- v / ln(10) para varios casos supercríticos.
    """
    selected = []

    for row in results:
        if row["state"] == "double_horizon" and np.isfinite(row["gamma_minus"]):
            selected.append(row)

    if len(selected) == 0:
        print("No hay casos de doble horizonte para graficar amplificación.")
        return

    # Elegimos hasta 5 casos para no saturar la gráfica.
    selected = selected[:5]

    rs = r_s(M)

    # Tiempo en unidades r_s/c.
    tau = np.linspace(0.0, 100.0, 1000)
    times = tau * rs / c

    plt.figure(figsize=(10, 6))

    for row in selected:
        logA = log10_amplification(row["gamma_minus"], times)
        label = rf"$k/k_c={row['k_over_kcrit']:.4f}$"
        plt.plot(tau, logA, label=label)

    plt.xlabel(r"$v/(r_s/c)$")
    plt.ylabel(r"$\log_{10} A$")
    plt.title(r"Amplificación formal $A\sim e^{\gamma_- v}$")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

if __name__ == "__main__":

    # 1. Reporte del caso crítico aproximado.
    critical_result = print_single_case_report(
        k=kcrit_base,
        Delta=Delta_base,
        xi=xi_base,
        label="caso crítico aproximado Delta=1, xi=1"
    )

    # 2. Reporte del caso base k=30.
    base_result = print_single_case_report(
        k=k_base,
        Delta=Delta_base,
        xi=xi_base,
        label="caso base k=30, Delta=1, xi=1"
    )

    # 3. Barrido cerca del crítico.
    sweep_results = run_near_critical_sweep(
        kcrit=kcrit_base,
        Delta=Delta_base,
        xi=xi_base
    )

    # 4. Guardar resultados.
    save_results_csv(
        sweep_results,
        filename="paso7_mass_inflation_resultados.csv"
    )

    # 5. Gráficas.
    plot_horizon_positions_near_critical(sweep_results)
    plot_trapped_width_near_critical(sweep_results)
    plot_gamma_near_critical(sweep_results)
    plot_log_gamma_near_critical(sweep_results)
    plot_log_amplification_curves(sweep_results)

    print("\n============================================================")
    print("LECTURA FINAL DEL PASO 7")
    print("============================================================")
    print("1. Si el estado es horizonless, no aparece horizonte interno r_-.")
    print("2. Si el estado es double_horizon, existe riesgo cinemático de mass inflation.")
    print("3. La magnitud gamma_- mide la tasa formal de blueshift interno.")
    print("4. Si gamma_-/gamma_Schw tiende a cero cerca del crítico,")
    print("   la rama extremal/casi extremal suaviza el riesgo de mass inflation.")
    print("5. Esto no sustituye a un análisis perturbativo dinámico completo,")
    print("   pero sí da un criterio cuantitativo para seleccionar ramas prometedoras.")
    print("============================================================\n")