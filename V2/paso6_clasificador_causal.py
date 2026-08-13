import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path

# ============================================================
# COSMOGÉNESIS ALPHA
# PASO 6 - CLASIFICADOR CAUSAL ROBUSTO DEL MODELO α
# ============================================================
#
# Objetivo:
#   Clasificar de forma robusta el estado causal del modelo alpha
#   maduro para combinaciones de parámetros (k, Delta, xi).
#
# Problema que corrige:
#   Los buscadores de raíces por cambio de signo pueden NO detectar
#   horizontes dobles/extremales, porque una raíz tangencial no cambia
#   de signo.
#
# Solución:
#   Clasificamos usando principalmente:
#
#       min_r f_alpha(r)
#       f''(r_min)
#
#   y usamos la búsqueda explícita de horizontes solo como diagnóstico
#   adicional.
#
# Clasificación:
#
#   horizonless:
#       f_min > +tol_f
#
#   critical_extremal:
#       |f_min| <= tol_f  y  f''(r_min) > 0
#
#   double_horizon:
#       f_min < -tol_f
#
#   ambiguous:
#       caso raro / numéricamente dudoso
#
# Salidas:
#   - CSV con todos los casos.
#   - Tabla resumen por consola.
#   - Mapas 2D del estado causal para cada xi.
#   - Mapas de r_min/r_s, f_min y f''.
#
# Nota:
#   Este script no demuestra estabilidad perturbativa.
#   Clasifica la estructura causal estática de la métrica efectiva.
# ============================================================


# ============================================================
# CONSTANTES FÍSICAS
# ============================================================

G = 6.67430e-11
c = 299792458.0
M_sun = 1.98847e30

# Masa de referencia: agujero negro astrofísico de 10 masas solares.
M = 10.0 * M_sun


# ============================================================
# CONFIGURACIÓN DEL PASO 6
# ============================================================

# Tolerancia principal para decidir si f_min está "pegado" a cero.
# Puedes endurecerla a 1e-8 o 1e-10 según lo fino que sea el barrido.
TOL_F = 1e-7

# Tolerancia para considerar que la segunda derivada es positiva.
# En nuestros casos f'' suele salir claramente positiva, del orden 1e-8 - 1e-7.
TOL_FPP = 1e-14

# Rango de barrido principal.
# Incluimos valores alrededor de las fronteras vistas en pasos 4 y 5.
K_VALUES = np.concatenate([
    np.linspace(2.0, 15.0, 27),
    np.linspace(16.0, 35.0, 39),
    np.linspace(36.0, 80.0, 23),
])

DELTA_VALUES = np.array([0.25, 0.50, 1.00, 2.00, 4.00, 8.00])
XI_VALUES = np.array([0.25, 0.50, 1.00, 2.00, 4.00])

# Casos críticos finos ya conocidos por los pasos anteriores.
# Los metemos explícitamente para que el clasificador los evalúe.
CRITICAL_CASES = [
    # Delta, xi, kcrit aproximado
    (1.00, 1.00, 26.819101000000),
    (0.50, 1.00, 27.849036000000),
    (4.00, 1.00, 22.473778000000),
    (1.00, 2.00, 6.883658681866),
]

OUTPUT_DIR = Path(".")
OUTPUT_CSV = OUTPUT_DIR / "paso6_clasificador_causal_resultados.csv"


# ============================================================
# FUNCIONES BASE DEL MODELO
# ============================================================

def r_s(M: float) -> float:
    """
    Radio de Schwarzschild.

    Parámetros:
        M: masa [kg]

    Devuelve:
        r_s [m]
    """
    return 2.0 * G * M / c**2


def rho_mean(M: float, r: float) -> float:
    """
    Densidad media dentro de una esfera de radio r.

    rho = 3M / (4*pi*r^3)

    Parámetros:
        M: masa [kg]
        r: radio [m]

    Devuelve:
        densidad [kg/m^3]
    """
    return 3.0 * M / (4.0 * np.pi * r**3)


def K_alpha(M: float, k: float) -> float:
    """
    Curvatura crítica alpha:

        K_alpha = (G^2/c^4) * rho_alpha^2
        rho_alpha = k * rho(r_s)

    Parámetros:
        M: masa [kg]
        k: parámetro adimensional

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
        k: parámetro adimensional

    Devuelve:
        L_alpha [m]
    """
    Ka = K_alpha(M, k)

    return (48.0 * G**2 * M**2 / (c**4 * Ka)) ** (1.0 / 6.0)


def Lambda_eff(M: float, k: float, xi: float) -> float:
    """
    Constante cosmológica efectiva del núcleo tipo de Sitter.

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


def smoothstep_c2(s):
    """
    Smoothstep quíntico C2:

        chi(s) = 6s^5 - 15s^4 + 10s^3

    Conecta 0 -> 1 con continuidad hasta segunda derivada.
    """
    return 6.0 * s**5 - 15.0 * s**4 + 10.0 * s**3


def chi_delta_from_x(x, Delta: float):
    """
    Función de transición C2 por tramos en x=K/K_alpha.

        chi = 0                     si x <= 1
        chi = smoothstep_c2(s)       si 1 < x < 1 + Delta
        chi = 1                     si x >= 1 + Delta

    Parámetros:
        x: valor o array de K/K_alpha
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

        x(r)=K_sch/K_alpha=(L_alpha/r)^6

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
    Perfil de masa efectiva regularizada:

        mu_alpha(x) = 1 - chi_delta(x) * [1 - xi*x^(-1/2)]

    Propiedades:
        - Exterior exacto:
              x <= 1 -> chi = 0 -> mu = 1

        - Centro regular:
              x grande -> chi = 1 -> mu = xi*x^(-1/2)
              como x=(L/r)^6, entonces x^(-1/2)=(r/L)^3

              mu ~ r^3

    Parámetros:
        M: masa [kg]
        r: radio o array [m]
        k: parámetro crítico
        Delta: anchura transición
        xi: intensidad núcleo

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
    Función métrica madura:

        f_alpha(r) = 1 - r_s * mu_alpha(r) / r

    Parámetros:
        M: masa [kg]
        r: radio o array [m]
        k: parámetro crítico
        Delta: anchura transición
        xi: intensidad núcleo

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

    f = 1.0 - (rs * mu / r_arr)

    if scalar_input:
        return float(f[0])

    return f


# ============================================================
# DERIVADAS NUMÉRICAS
# ============================================================

def derivative_5_point(func, x: float, h: float) -> float:
    """
    Primera derivada con stencil centrado de 5 puntos:

        f'(x) ≈ [-f(x+2h)+8f(x+h)-8f(x-h)+f(x-2h)] / (12h)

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

        f''(x) ≈ [-f(x+2h)+16f(x+h)-30f(x)
                  +16f(x-h)-f(x-2h)] / (12h^2)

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
# BÚSQUEDA DE MÍNIMO DE f(r)
# ============================================================

def find_minimum_f(M: float, k: float, Delta: float, xi: float):
    """
    Encuentra el mínimo global relevante de f_alpha(r) en una región radial amplia.

    La región incluye:
        - centro profundo
        - entorno de r_s
        - entorno de L_alpha

    Devuelve:
        r_min [m]
        f_min
    """
    rs = r_s(M)
    La = L_alpha(M, k)

    r_lower = 1e-5 * rs
    r_upper = max(4.0 * rs, 3.0 * La)

    # Malla logarítmica para el centro.
    r_log = np.logspace(np.log10(r_lower), np.log10(r_upper), 18000)

    # Mallas lineales densas alrededor de escalas importantes.
    r_lin_rs = np.linspace(0.4 * rs, 1.6 * rs, 22000)
    r_lin_La = np.linspace(0.4 * La, 1.6 * La, 22000)

    r_grid = np.unique(np.sort(np.concatenate([r_log, r_lin_rs, r_lin_La])))

    f_grid = f_alpha(M, r_grid, k, Delta, xi)

    idx = np.nanargmin(f_grid)

    # Refinamiento local alrededor del mínimo encontrado.
    i0 = max(0, idx - 30)
    i1 = min(len(r_grid) - 1, idx + 30)

    a = r_grid[i0]
    b = r_grid[i1]

    r_refined = np.linspace(a, b, 25000)
    f_refined = f_alpha(M, r_refined, k, Delta, xi)

    idx2 = np.nanargmin(f_refined)

    r_min = float(r_refined[idx2])
    f_min = float(f_refined[idx2])

    return r_min, f_min


# ============================================================
# BÚSQUEDA DE HORIZONTES COMO DIAGNÓSTICO
# ============================================================

def bisection_root(func, a: float, b: float, tol: float = 1e-12, max_iter: int = 200):
    """
    Raíz por bisección en [a,b] cuando hay cambio de signo.
    """
    fa = func(a)
    fb = func(b)

    if abs(fa) < tol:
        return a

    if abs(fb) < tol:
        return b

    if fa * fb > 0.0:
        raise ValueError("El intervalo no encierra una raíz por cambio de signo.")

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


def find_horizons_by_sign_change(M: float, k: float, Delta: float, xi: float):
    """
    Busca horizontes mediante cambios de signo de f(r).

    Advertencia:
        Este método NO detecta bien raíces dobles tangenciales.
        Por eso solo lo usamos como diagnóstico auxiliar.

    Devuelve:
        lista de raíces [m]
    """
    rs = r_s(M)
    La = L_alpha(M, k)

    r_min = 1e-6 * rs
    r_max = max(4.0 * rs, 3.0 * La)

    r_log = np.logspace(np.log10(r_min), np.log10(r_max), 10000)
    r_lin_rs = np.linspace(0.4 * rs, 1.6 * rs, 18000)
    r_lin_La = np.linspace(0.4 * La, 1.6 * La, 18000)

    r_grid = np.unique(np.sort(np.concatenate([r_log, r_lin_rs, r_lin_La])))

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
            except ValueError:
                pass

    # Limpieza de duplicados.
    roots = sorted(roots)
    clean_roots = []

    for root in roots:
        if not clean_roots:
            clean_roots.append(root)
        else:
            if abs(root - clean_roots[-1]) > 1e-6 * rs:
                clean_roots.append(root)

    return clean_roots


# ============================================================
# CLASIFICADOR CAUSAL
# ============================================================

def classify_causal_state(f_min: float, fpp_min: float, tol_f: float = TOL_F):
    """
    Clasifica el estado causal usando f_min y f''(r_min).

    Parámetros:
        f_min: mínimo de f_alpha(r)
        fpp_min: segunda derivada en el mínimo
        tol_f: tolerancia para considerar f_min ~ 0

    Devuelve:
        estado causal como string.
    """
    if f_min > tol_f:
        return "horizonless"

    if abs(f_min) <= tol_f and fpp_min > TOL_FPP:
        return "critical_extremal"

    if f_min < -tol_f:
        return "double_horizon"

    return "ambiguous"


def state_to_code(state: str) -> int:
    """
    Convierte estado causal a código numérico para mapas.

        horizonless        -> 0
        critical_extremal  -> 1
        double_horizon     -> 2
        ambiguous          -> 3
    """
    mapping = {
        "horizonless": 0,
        "critical_extremal": 1,
        "double_horizon": 2,
        "ambiguous": 3,
    }

    return mapping.get(state, 3)


def analyze_case(k: float, Delta: float, xi: float):
    """
    Analiza una combinación (k, Delta, xi).

    Calcula:
        - L_alpha/r_s
        - Lambda_eff
        - r_min/r_s
        - f_min
        - f'(r_min)
        - f''(r_min)
        - kappa_min
        - kappa_min normalizada respecto a Schwarzschild
        - horizontes detectados por cambio de signo
        - estado causal robusto

    Devuelve:
        diccionario con resultados.
    """
    rs = r_s(M)
    La = L_alpha(M, k)
    Lam = Lambda_eff(M, k, xi)

    r_min, f_min = find_minimum_f(M, k, Delta, xi)

    def f_scalar(r):
        return f_alpha(M, r, k, Delta, xi)

    # Paso de derivada:
    # suficientemente pequeño respecto a r_s, pero no absurdo para evitar ruido.
    h = 1e-5 * rs

    fp_min = derivative_5_point(f_scalar, r_min, h)
    fpp_min = second_derivative_5_point(f_scalar, r_min, h)

    # Gravedad superficial formal evaluada en el punto mínimo.
    # En el caso crítico debería tender a cero.
    kappa_min = 0.5 * c**2 * abs(fp_min)

    # Escala de gravedad superficial Schwarzschild:
    # kappa_S = c^2/(2 r_s)
    kappa_schw = c**2 / (2.0 * rs)
    kappa_norm = kappa_min / kappa_schw

    horizons = find_horizons_by_sign_change(M, k, Delta, xi)
    num_h = len(horizons)

    r_minus_over_rs = np.nan
    r_plus_over_rs = np.nan
    trapped_width_over_rs = np.nan

    if num_h == 1:
        r_plus_over_rs = horizons[0] / rs

    elif num_h >= 2:
        r_minus_over_rs = horizons[0] / rs
        r_plus_over_rs = horizons[-1] / rs
        trapped_width_over_rs = (horizons[-1] - horizons[0]) / rs

    state = classify_causal_state(f_min, fpp_min, TOL_F)

    result = {
        "k": float(k),
        "Delta": float(Delta),
        "xi": float(xi),
        "L_alpha_over_rs": float(La / rs),
        "Lambda_eff": float(Lam),
        "r_min_over_rs": float(r_min / rs),
        "f_min": float(f_min),
        "fp_min": float(fp_min),
        "fpp_min": float(fpp_min),
        "kappa_min": float(kappa_min),
        "kappa_schw": float(kappa_schw),
        "kappa_min_over_kappa_schw": float(kappa_norm),
        "num_horizons_detected": int(num_h),
        "r_minus_over_rs": float(r_minus_over_rs) if np.isfinite(r_minus_over_rs) else np.nan,
        "r_plus_over_rs": float(r_plus_over_rs) if np.isfinite(r_plus_over_rs) else np.nan,
        "trapped_width_over_rs": float(trapped_width_over_rs) if np.isfinite(trapped_width_over_rs) else np.nan,
        "causal_state": state,
        "causal_state_code": state_to_code(state),
    }

    return result


# ============================================================
# GENERACIÓN DE CASOS
# ============================================================

def build_cases():
    """
    Construye la lista de casos del barrido.

    Incluye:
        - malla general K_VALUES x DELTA_VALUES x XI_VALUES
        - casos críticos finos añadidos explícitamente
    """
    cases = []

    for xi in XI_VALUES:
        for Delta in DELTA_VALUES:
            for k in K_VALUES:
                cases.append((float(k), float(Delta), float(xi)))

    # Añadimos casos críticos explícitos.
    for Delta, xi, kcrit in CRITICAL_CASES:
        cases.append((float(kcrit), float(Delta), float(xi)))

        # Añadimos pequeñas perturbaciones sub/supercríticas alrededor.
        cases.append((float(kcrit * 0.999), float(Delta), float(xi)))
        cases.append((float(kcrit * 1.001), float(Delta), float(xi)))

    # Eliminamos duplicados aproximados.
    clean_cases = []
    seen = set()

    for k, Delta, xi in cases:
        key = (round(k, 12), round(Delta, 12), round(xi, 12))
        if key not in seen:
            seen.add(key)
            clean_cases.append((k, Delta, xi))

    return clean_cases


# ============================================================
# GUARDADO CSV
# ============================================================

def save_results_csv(results, filename: Path):
    """
    Guarda los resultados en CSV.
    """
    fieldnames = [
        "k",
        "Delta",
        "xi",
        "L_alpha_over_rs",
        "Lambda_eff",
        "r_min_over_rs",
        "f_min",
        "fp_min",
        "fpp_min",
        "kappa_min",
        "kappa_schw",
        "kappa_min_over_kappa_schw",
        "num_horizons_detected",
        "r_minus_over_rs",
        "r_plus_over_rs",
        "trapped_width_over_rs",
        "causal_state",
        "causal_state_code",
    ]

    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for row in results:
            writer.writerow(row)

    print(f"\nResultados guardados en: {filename.resolve()}")


# ============================================================
# RESÚMENES
# ============================================================

def print_summary(results):
    """
    Imprime resumen del barrido causal.
    """
    print("\n============================================================")
    print("COSMOGÉNESIS ALPHA - PASO 6")
    print("CLASIFICADOR CAUSAL ROBUSTO")
    print("============================================================")
    print(f"M/M_sun               = {M / M_sun:.6f}")
    print(f"r_s                   = {r_s(M):.12e} m")
    print(f"TOL_F                 = {TOL_F:.3e}")
    print(f"TOL_FPP               = {TOL_FPP:.3e}")
    print("------------------------------------------------------------")

    counts = {}

    for row in results:
        state = row["causal_state"]
        counts[state] = counts.get(state, 0) + 1

    total = len(results)

    print(f"Total de casos analizados: {total}")
    print("------------------------------------------------------------")

    for state in ["horizonless", "critical_extremal", "double_horizon", "ambiguous"]:
        n = counts.get(state, 0)
        pct = 100.0 * n / total if total > 0 else 0.0
        print(f"{state:20s}: {n:5d} casos | {pct:7.3f}%")

    print("------------------------------------------------------------")
    print("CASOS CRÍTICOS / EXTREMALES DETECTADOS")
    print("------------------------------------------------------------")

    critical = [r for r in results if r["causal_state"] == "critical_extremal"]

    if not critical:
        print("No se detectaron casos críticos con la tolerancia actual.")
        print("Puedes relajar TOL_F, por ejemplo a 1e-6, si el barrido es grueso.")
    else:
        critical_sorted = sorted(
            critical,
            key=lambda row: (row["xi"], row["Delta"], row["k"])
        )

        for row in critical_sorted:
            print(
                f"Delta={row['Delta']:5.2f} | "
                f"xi={row['xi']:5.2f} | "
                f"k={row['k']:14.9f} | "
                f"L/rs={row['L_alpha_over_rs']:10.6f} | "
                f"rmin/rs={row['r_min_over_rs']:10.6f} | "
                f"fmin={row['f_min']: .3e} | "
                f"fpp={row['fpp_min']: .3e} | "
                f"kappa/kappaS={row['kappa_min_over_kappa_schw']: .3e} | "
                f"N_h={row['num_horizons_detected']}"
            )

    print("------------------------------------------------------------")
    print("MEJORES CASOS DOBLE HORIZONTE CON KAPPA MÍNIMA BAJA")
    print("------------------------------------------------------------")

    double = [r for r in results if r["causal_state"] == "double_horizon"]

    if not double:
        print("No se detectaron casos de doble horizonte.")
    else:
        double_sorted = sorted(
            double,
            key=lambda row: row["kappa_min_over_kappa_schw"]
        )

        for row in double_sorted[:15]:
            print(
                f"Delta={row['Delta']:5.2f} | "
                f"xi={row['xi']:5.2f} | "
                f"k={row['k']:14.9f} | "
                f"rmin/rs={row['r_min_over_rs']:10.6f} | "
                f"fmin={row['f_min']: .3e} | "
                f"N_h={row['num_horizons_detected']} | "
                f"r-={row['r_minus_over_rs']:10.6f} | "
                f"r+={row['r_plus_over_rs']:10.6f} | "
                f"width={row['trapped_width_over_rs']:10.6f}"
            )

    print("============================================================\n")


def print_cases_near_known_critical(results):
    """
    Imprime de forma separada los casos alrededor de los kcrit conocidos.
    """
    print("\n============================================================")
    print("CASOS ALREDEDOR DE LOS kcrit CONOCIDOS")
    print("============================================================")

    for Delta_target, xi_target, kcrit in CRITICAL_CASES:
        print("------------------------------------------------------------")
        print(
            f"Referencia: Delta={Delta_target}, xi={xi_target}, "
            f"kcrit≈{kcrit:.12f}"
        )
        print("------------------------------------------------------------")

        selected = []

        for row in results:
            same_delta = abs(row["Delta"] - Delta_target) < 1e-12
            same_xi = abs(row["xi"] - xi_target) < 1e-12
            near_k = abs(row["k"] - kcrit) / kcrit < 0.003

            if same_delta and same_xi and near_k:
                selected.append(row)

        selected = sorted(selected, key=lambda row: row["k"])

        for row in selected:
            print(
                f"k={row['k']:14.9f} | "
                f"state={row['causal_state']:18s} | "
                f"fmin={row['f_min']: .6e} | "
                f"fpp={row['fpp_min']: .6e} | "
                f"rmin/rs={row['r_min_over_rs']:.9f} | "
                f"N_h={row['num_horizons_detected']} | "
                f"kappa/kappaS={row['kappa_min_over_kappa_schw']:.6e}"
            )

    print("============================================================\n")


# ============================================================
# GRÁFICAS
# ============================================================

def make_grid_for_xi(results, xi_value: float, quantity: str):
    """
    Construye una rejilla 2D para un xi concreto.

    Eje x: k
    Eje y: Delta

    Parámetros:
        results: lista de diccionarios
        xi_value: valor de xi
        quantity: clave a representar

    Devuelve:
        k_values_sorted
        delta_values_sorted
        grid
    """
    rows = [
        row for row in results
        if abs(row["xi"] - xi_value) < 1e-12
        and row["k"] in set(float(k) for k in K_VALUES)
    ]

    k_values = sorted(set(row["k"] for row in rows))
    delta_values = sorted(set(row["Delta"] for row in rows))

    grid = np.full((len(delta_values), len(k_values)), np.nan)

    for row in rows:
        i = delta_values.index(row["Delta"])
        j = k_values.index(row["k"])

        value = row[quantity]

        if isinstance(value, str):
            value = state_to_code(value)

        grid[i, j] = value

    return np.array(k_values), np.array(delta_values), grid


def plot_causal_state_maps(results):
    """
    Dibuja mapas del estado causal para cada xi.
    """
    for xi in XI_VALUES:
        k_values, delta_values, grid = make_grid_for_xi(results, xi, "causal_state")

        plt.figure(figsize=(10, 6))
        im = plt.imshow(
            grid,
            origin="lower",
            aspect="auto",
            extent=[
                np.min(k_values),
                np.max(k_values),
                np.min(delta_values),
                np.max(delta_values),
            ],
            interpolation="nearest",
            vmin=0,
            vmax=3,
        )

        cbar = plt.colorbar(im)
        cbar.set_label("Estado causal")
        cbar.set_ticks([0, 1, 2, 3])
        cbar.set_ticklabels([
            "horizonless",
            "critical",
            "double",
            "ambiguous",
        ])

        plt.xlabel("k")
        plt.ylabel(r"$\Delta$")
        plt.title(rf"Paso 6: mapa causal robusto para $\xi={xi}$")
        plt.tight_layout()
        plt.show()


def plot_fmin_maps(results):
    """
    Dibuja mapas de f_min para cada xi.
    """
    for xi in XI_VALUES:
        k_values, delta_values, grid = make_grid_for_xi(results, xi, "f_min")

        plt.figure(figsize=(10, 6))
        im = plt.imshow(
            grid,
            origin="lower",
            aspect="auto",
            extent=[
                np.min(k_values),
                np.max(k_values),
                np.min(delta_values),
                np.max(delta_values),
            ],
            interpolation="nearest",
        )

        plt.colorbar(im, label=r"$f_{\min}$")
        plt.contour(
            k_values,
            delta_values,
            grid,
            levels=[0.0],
            linewidths=1.5,
        )

        plt.xlabel("k")
        plt.ylabel(r"$\Delta$")
        plt.title(rf"Paso 6: $f_{{min}}$ y frontera $f_{{min}}=0$ para $\xi={xi}$")
        plt.tight_layout()
        plt.show()


def plot_rmin_maps(results):
    """
    Dibuja mapas de r_min/r_s para cada xi.
    """
    for xi in XI_VALUES:
        k_values, delta_values, grid = make_grid_for_xi(results, xi, "r_min_over_rs")

        plt.figure(figsize=(10, 6))
        im = plt.imshow(
            grid,
            origin="lower",
            aspect="auto",
            extent=[
                np.min(k_values),
                np.max(k_values),
                np.min(delta_values),
                np.max(delta_values),
            ],
            interpolation="nearest",
        )

        plt.colorbar(im, label=r"$r_{min}/r_s$")
        plt.xlabel("k")
        plt.ylabel(r"$\Delta$")
        plt.title(rf"Paso 6: posición del mínimo para $\xi={xi}$")
        plt.tight_layout()
        plt.show()


def plot_fpp_maps(results):
    """
    Dibuja mapas de log10(f'') cuando f'' es positiva.
    """
    for xi in XI_VALUES:
        k_values, delta_values, grid = make_grid_for_xi(results, xi, "fpp_min")

        grid_log = np.full_like(grid, np.nan, dtype=float)
        mask = grid > 0.0
        grid_log[mask] = np.log10(grid[mask])

        plt.figure(figsize=(10, 6))
        im = plt.imshow(
            grid_log,
            origin="lower",
            aspect="auto",
            extent=[
                np.min(k_values),
                np.max(k_values),
                np.min(delta_values),
                np.max(delta_values),
            ],
            interpolation="nearest",
        )

        plt.colorbar(im, label=r"$\log_{10}(f''(r_{min}))$")
        plt.xlabel("k")
        plt.ylabel(r"$\Delta$")
        plt.title(rf"Paso 6: curvatura del mínimo para $\xi={xi}$")
        plt.tight_layout()
        plt.show()


def plot_known_critical_curves(results):
    """
    Para cada caso crítico conocido, dibuja f_min frente a k
    alrededor de la transición.
    """
    for Delta_target, xi_target, kcrit in CRITICAL_CASES:
        rows = [
            row for row in results
            if abs(row["Delta"] - Delta_target) < 1e-12
            and abs(row["xi"] - xi_target) < 1e-12
        ]

        rows = sorted(rows, key=lambda row: row["k"])

        k_values = np.array([row["k"] for row in rows])
        fmins = np.array([row["f_min"] for row in rows])

        mask = (k_values > 0.90 * kcrit) & (k_values < 1.10 * kcrit)

        if np.count_nonzero(mask) < 3:
            continue

        plt.figure(figsize=(10, 6))
        plt.plot(k_values[mask], fmins[mask], marker="o")
        plt.axhline(0.0, linewidth=1.0)
        plt.axvline(kcrit, linestyle="--", label=rf"$k_c≈{kcrit:.6f}$")

        plt.xlabel("k")
        plt.ylabel(r"$f_{min}$")
        plt.title(
            rf"Paso 6: transición causal cerca de "
            rf"$\Delta={Delta_target}$, $\xi={xi_target}$"
        )
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

def main():
    """
    Ejecuta el Paso 6 completo.
    """
    cases = build_cases()
    total = len(cases)

    results = []

    print("\n============================================================")
    print("COSMOGÉNESIS ALPHA - PASO 6")
    print("CLASIFICADOR CAUSAL ROBUSTO DEL MODELO α")
    print("============================================================")
    print(f"Total de casos a evaluar: {total}")
    print("============================================================\n")

    for idx, (k, Delta, xi) in enumerate(cases, start=1):
        result = analyze_case(k, Delta, xi)
        results.append(result)

        print(
            f"[{idx:04d}/{total}] "
            f"k={k:12.6f} | "
            f"Delta={Delta:5.2f} | "
            f"xi={xi:5.2f} | "
            f"state={result['causal_state']:18s} | "
            f"fmin={result['f_min']: .3e} | "
            f"fpp={result['fpp_min']: .3e} | "
            f"rmin/rs={result['r_min_over_rs']:.6f} | "
            f"N_h={result['num_horizons_detected']}"
        )

    save_results_csv(results, OUTPUT_CSV)

    print_summary(results)
    print_cases_near_known_critical(results)

    # Gráficas principales.
    plot_causal_state_maps(results)
    plot_fmin_maps(results)
    plot_rmin_maps(results)
    plot_fpp_maps(results)
    plot_known_critical_curves(results)

    print("\n============================================================")
    print("PASO 6 COMPLETADO")
    print("============================================================")
    print("Lectura esperada:")
    print("1) horizonless       -> f_min > 0")
    print("2) critical_extremal -> |f_min| ~ 0 y f'' > 0")
    print("3) double_horizon    -> f_min < 0")
    print("4) N_h es diagnóstico auxiliar, no criterio único.")
    print("============================================================\n")


if __name__ == "__main__":
    main()