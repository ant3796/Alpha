import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path

# ============================================================
# COSMOGÉNESIS ALPHA
# PASO 10 - COMPARACIÓN CON MODELOS REGULARES CONOCIDOS
# ============================================================
#
# Objetivo:
#   Comparar la ley de escala crítica del modelo alpha con modelos
#   conocidos que también presentan horizontes dobles/extremales.
#
# Modelos incluidos:
#
#   1. Reissner-Nordström       control clásico exacto
#   2. Hayward                  agujero negro regular
#   3. Bardeen                  agujero negro regular
#   4. Dymnikova                agujero negro regular tipo de Sitter
#   5. Alpha C2                 modelo alpha maduro con transición quíntica
#
# Pregunta:
#   ¿La ley:
#
#       r_+ - r_- ~ epsilon^(1/2)
#       gamma_-   ~ epsilon^(1/2)
#       |f_min|   ~ epsilon
#
#   es exclusiva del modelo alpha o aparece universalmente
#   en cualquier bifurcación extremal de raíz doble?
#
# Lectura esperada:
#   En una raíz doble genérica:
#
#       f(r,p) ~ A(p-p_c) + B(r-r_c)^2
#
#   Por tanto:
#
#       r_+ - r_- ~ sqrt(|p-p_c|)
#       |f'(r_-)| ~ sqrt(|p-p_c|)
#       |f_min|   ~ |p-p_c|
#
# Si todos los modelos dan exponentes cercanos a:
#
#       width  -> 1/2
#       gamma  -> 1/2
#       fmin   -> 1
#
# entonces el exponente NO es exclusivo del modelo alpha.
# La aportación alpha estaría en el mecanismo geométrico:
#
#       regularización por curvatura,
#       exterior Schwarzschild exacto,
#       masa efectiva cúbica,
#       núcleo de Sitter emergente,
#       frontera crítica parametrizada por k, Delta, xi.
#
# ============================================================


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

OUTPUT_RESULTS_CSV = Path("paso10_comparacion_modelos_regulares_resultados.csv")
OUTPUT_FITS_CSV = Path("paso10_comparacion_modelos_regulares_ajustes.csv")

MAKE_PLOTS = True

# Usamos unidades adimensionales:
#
#   y = r / r_s
#
# En estas unidades, Schwarzschild puro es:
#
#   f(y) = 1 - 1/y
#
# y la escala de gamma normalizada cumple:
#
#   gamma / gamma_Schw = |df/dy| en el horizonte.
#
# Porque:
#
#   gamma = c |df/dr| / 2
#   df/dr = (1/r_s) df/dy
#   gamma_Schw = c/(2r_s)
#
# Luego:
#
#   gamma/gamma_Schw = |df/dy|


# ============================================================
# UTILIDADES NUMÉRICAS
# ============================================================

def derivative_5_point(func, x: float, h: float = 1e-6) -> float:
    """
    Derivada primera con stencil centrado de 5 puntos.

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


def golden_section_minimize(func, a: float, b: float, tol: float = 1e-13, max_iter: int = 400):
    """
    Minimización por sección áurea en [a,b].

    No requiere scipy.

    Parámetros:
        func: función escalar
        a: extremo inferior
        b: extremo superior
        tol: tolerancia absoluta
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


def find_minimum_f(model_func, param: float, y_min: float = 1e-6, y_max: float = 6.0):
    """
    Encuentra el mínimo relevante de f(y,param).

    Usa:
        1. malla mixta log + lineal;
        2. refinamiento local por sección áurea.

    Parámetros:
        model_func: función f(y,param)
        param: parámetro del modelo
        y_min: radio mínimo adimensional
        y_max: radio máximo adimensional

    Devuelve:
        y_at_min, f_min
    """
    y_log = np.logspace(np.log10(y_min), np.log10(y_max), 18000)
    y_lin_1 = np.linspace(1e-4, y_max, 22000)
    y_lin_2 = np.linspace(0.1, 2.0, 22000)

    y_grid = np.unique(np.sort(np.concatenate([y_log, y_lin_1, y_lin_2])))

    def f_scalar(y):
        return model_func(y, param)

    f_grid = f_scalar(y_grid)

    idx = int(np.nanargmin(f_grid))

    i0 = max(0, idx - 40)
    i1 = min(len(y_grid) - 1, idx + 40)

    a = float(y_grid[i0])
    b = float(y_grid[i1])

    y_minimum, f_minimum = golden_section_minimize(
        f_scalar,
        a,
        b,
        tol=1e-13,
        max_iter=400
    )

    return y_minimum, f_minimum


def bisection_root(func, a: float, b: float, tol: float = 1e-13, max_iter: int = 400):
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


def find_two_horizons_from_minimum(model_func, param: float, y_minimum: float, f_minimum: float):
    """
    Encuentra los dos horizontes alrededor del mínimo.

    Se asume que:
        f_minimum < 0

    Devuelve:
        y_minus, y_plus
    """
    if f_minimum >= 0.0:
        return np.nan, np.nan

    def f_scalar(y):
        return model_func(y, param)

    # --------------------------------------------------------
    # Bracket izquierdo:
    # cerca del centro los modelos regulares suelen volver a f>0.
    # En Reissner-Nordström, f también diverge positivamente.
    # --------------------------------------------------------
    step0 = 1e-10
    step = step0
    left_outer = y_minimum - step

    for _ in range(500):
        if left_outer <= 1e-10:
            left_outer = 1e-10
            break

        if f_scalar(left_outer) > 0.0:
            break

        step *= 1.5
        left_outer = y_minimum - step

    if f_scalar(left_outer) <= 0.0:
        return np.nan, np.nan

    try:
        y_minus = bisection_root(
            f_scalar,
            left_outer,
            y_minimum,
            tol=1e-13,
            max_iter=400
        )
    except Exception:
        return np.nan, np.nan

    # --------------------------------------------------------
    # Bracket derecho:
    # en el exterior f -> 1.
    # --------------------------------------------------------
    step = step0
    right_outer = y_minimum + step

    for _ in range(500):
        if right_outer > 20.0:
            break

        if f_scalar(right_outer) > 0.0:
            break

        step *= 1.5
        right_outer = y_minimum + step

    if f_scalar(right_outer) <= 0.0:
        return np.nan, np.nan

    try:
        y_plus = bisection_root(
            f_scalar,
            y_minimum,
            right_outer,
            tol=1e-13,
            max_iter=400
        )
    except Exception:
        return np.nan, np.nan

    return y_minus, y_plus


def refine_critical_parameter(model_func, p_left: float, p_right: float, tol_p: float = 1e-13):
    """
    Refina el parámetro crítico resolviendo:

        min_y f(y,p) = 0

    mediante bisección.

    El bracket debe encerrar un cambio de signo en f_min.

    Parámetros:
        model_func: f(y,p)
        p_left: extremo izquierdo del bracket
        p_right: extremo derecho del bracket
        tol_p: tolerancia en p

    Devuelve:
        p_crit, y_crit, f_crit
    """
    y_left, f_left = find_minimum_f(model_func, p_left)
    y_right, f_right = find_minimum_f(model_func, p_right)

    if f_left * f_right > 0.0:
        raise RuntimeError(
            f"El bracket no encierra transición crítica: "
            f"f_left={f_left:.6e}, f_right={f_right:.6e}"
        )

    left = p_left
    right = p_right
    fl = f_left

    for _ in range(120):
        mid = 0.5 * (left + right)
        _, fm = find_minimum_f(model_func, mid)

        if abs(fm) < 1e-13 or abs(right - left) < tol_p:
            pcrit = mid
            ycrit, fcrit = find_minimum_f(model_func, pcrit)
            return pcrit, ycrit, fcrit

        if fl * fm <= 0.0:
            right = mid
        else:
            left = mid
            fl = fm

    pcrit = 0.5 * (left + right)
    ycrit, fcrit = find_minimum_f(model_func, pcrit)

    return pcrit, ycrit, fcrit


def fit_power_law(x, y, label: str):
    """
    Ajusta:

        y = C x^p

    usando regresión lineal en log10.

    Devuelve:
        label, p, C, R2, n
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


# ============================================================
# MODELO ALPHA DIMENSIONLESS
# ============================================================

def alpha_L_over_rs(k: float) -> float:
    """
    L_alpha/r_s para el modelo alpha.

    Derivación:
        x(r_s) = K_sch(r_s)/K_alpha
               = (L_alpha/r_s)^6

    Con:
        K_alpha = (G^2/c^4) [k * 3M/(4pi r_s^3)]^2
        K_sch(r_s) = 48 G^2 M^2/(c^4 r_s^6)

    Se obtiene:
        (L_alpha/r_s)^6 = 256*pi^2/(3 k^2)
    """
    return ((256.0 * np.pi**2) / (3.0 * k**2)) ** (1.0 / 6.0)


def alpha_chi_c2_from_x(x, Delta: float = 1.0):
    """
    Transición C2 compacta del modelo alpha.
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
        chi[mask_mid] = 6.0 * s**5 - 15.0 * s**4 + 10.0 * s**3

    if scalar_input:
        return float(chi[0])

    return chi


def f_alpha_c2(y, k: float, Delta: float = 1.0, xi: float = 1.0):
    """
    Modelo alpha maduro en unidades y=r/r_s.

        f_alpha(y) = 1 - mu_alpha(y)/y

    donde:
        x(y) = (L_alpha/(r_s y))^6 = (Lbar/y)^6
        mu = 1 - chi(x)[1 - xi x^(-1/2)]
    """
    y_arr = np.asarray(y, dtype=float)

    scalar_input = False
    if y_arr.ndim == 0:
        y_arr = y_arr.reshape(1)
        scalar_input = True

    Lbar = alpha_L_over_rs(k)

    x = (Lbar / y_arr) ** 6
    chi = alpha_chi_c2_from_x(x, Delta)

    mu = 1.0 - chi * (1.0 - xi * x**(-0.5))

    f = 1.0 - mu / y_arr

    if scalar_input:
        return float(f[0])

    return f


# ============================================================
# MODELOS COMPARATIVOS
# ============================================================

def f_reissner_nordstrom(y, q: float):
    """
    Reissner-Nordström en unidades y=r/r_s, r_s=2M.

    Forma estándar:
        f(r) = 1 - 2M/r + Q^2/r^2

    Si y=r/(2M) y q=Q/M:
        f(y) = 1 - 1/y + q^2/(4y^2)

    Horizonte extremal:
        q_c = 1
    """
    y_arr = np.asarray(y, dtype=float)
    return 1.0 - 1.0 / y_arr + (q**2) / (4.0 * y_arr**2)


def f_hayward(y, lbar: float):
    """
    Hayward en unidades r_s=2M=1.

    Forma:
        f(r) = 1 - 2M r^2/(r^3 + 2M l^2)

    Con r_s=2M=1:
        f(y) = 1 - y^2/(y^3 + lbar^2)
    """
    y_arr = np.asarray(y, dtype=float)
    return 1.0 - y_arr**2 / (y_arr**3 + lbar**2)


def f_bardeen(y, gbar: float):
    """
    Bardeen en unidades r_s=2M=1.

    Forma:
        f(r) = 1 - 2M r^2/(r^2 + g^2)^(3/2)

    Con r_s=2M=1:
        f(y) = 1 - y^2/(y^2 + gbar^2)^(3/2)
    """
    y_arr = np.asarray(y, dtype=float)
    return 1.0 - y_arr**2 / ((y_arr**2 + gbar**2) ** 1.5)


def f_dymnikova(y, abar: float):
    """
    Modelo tipo Dymnikova en unidades r_s=1.

    Usamos una masa efectiva:
        mu(y) = 1 - exp[-(y/a)^3]

    Entonces:
        f(y) = 1 - mu(y)/y

    Esto produce:
        mu ~ (y/a)^3 cerca del centro,
    y por tanto un núcleo tipo de Sitter.
    """
    y_arr = np.asarray(y, dtype=float)

    z = (y_arr / abar) ** 3
    mu = 1.0 - np.exp(-z)

    return 1.0 - mu / y_arr


# ============================================================
# REGISTRO DE MODELOS
# ============================================================

MODELS = [
    {
        "name": "Reissner_Nordstrom_control",
        "kind": "classical_charged",
        "param_name": "q=Q/M",
        "func": f_reissner_nordstrom,
        "bracket": (0.2, 1.4),
        "double_side": "below",
        "description": "Control clásico exacto con horizonte extremal en q=1.",
    },
    {
        "name": "Hayward",
        "kind": "regular_black_hole",
        "param_name": "l/r_s",
        "func": f_hayward,
        "bracket": (0.05, 1.2),
        "double_side": "below",
        "description": "Agujero negro regular con núcleo de Sitter efectivo.",
    },
    {
        "name": "Bardeen",
        "kind": "regular_black_hole",
        "param_name": "g/r_s",
        "func": f_bardeen,
        "bracket": (0.05, 1.2),
        "double_side": "below",
        "description": "Agujero negro regular tipo Bardeen.",
    },
    {
        "name": "Dymnikova_like",
        "kind": "regular_black_hole",
        "param_name": "a/r_s",
        "func": f_dymnikova,
        "bracket": (0.05, 2.0),
        "double_side": "below",
        "description": "Masa efectiva exponencial con núcleo tipo de Sitter.",
    },
    {
        "name": "Alpha_C2",
        "kind": "alpha_curvature_triggered",
        "param_name": "k",
        "func": f_alpha_c2,
        "bracket": (10.0, 40.0),
        "double_side": "above",
        "description": "Modelo alpha maduro con transición compacta C2, Delta=1, xi=1.",
    },
]


# ============================================================
# ANÁLISIS DE UN MODELO
# ============================================================

def parameter_from_epsilon(pcrit: float, eps: float, double_side: str):
    """
    Construye el parámetro en la rama de doble horizonte.

    Si double_side == 'above':
        p = pcrit * (1 + eps)

    Si double_side == 'below':
        p = pcrit * (1 - eps)
    """
    if double_side == "above":
        return pcrit * (1.0 + eps)

    if double_side == "below":
        return pcrit * (1.0 - eps)

    raise ValueError("double_side debe ser 'above' o 'below'.")


def analyze_model_case(model, pcrit: float, ycrit: float, fcrit: float, eps: float):
    """
    Analiza un caso supercrítico, entendido como caso en la rama
    de doble horizonte.

    Devuelve:
        diccionario con resultados.
    """
    model_func = model["func"]
    double_side = model["double_side"]

    p = parameter_from_epsilon(pcrit, eps, double_side)

    y_minimum, f_minimum = find_minimum_f(model_func, p)

    y_minus, y_plus = find_two_horizons_from_minimum(
        model_func,
        p,
        y_minimum,
        f_minimum
    )

    fp_minus = np.nan
    fp_plus = np.nan
    gamma_minus_over_schw = np.nan
    gamma_plus_over_schw = np.nan

    if np.isfinite(y_minus) and np.isfinite(y_plus):
        def f_scalar(y):
            return model_func(y, p)

        fp_minus = derivative_5_point(f_scalar, y_minus, h=1e-6)
        fp_plus = derivative_5_point(f_scalar, y_plus, h=1e-6)

        # En unidades y=r/r_s:
        # gamma/gamma_Schw = |df/dy|
        gamma_minus_over_schw = abs(fp_minus)
        gamma_plus_over_schw = abs(fp_plus)

    width = (y_plus - y_minus) if np.isfinite(y_minus) and np.isfinite(y_plus) else np.nan

    return {
        "model": model["name"],
        "kind": model["kind"],
        "param_name": model["param_name"],
        "description": model["description"],
        "double_side": double_side,
        "pcrit": float(pcrit),
        "ycrit": float(ycrit),
        "fcrit": float(fcrit),
        "eps": float(eps),
        "param": float(p),
        "y_min": float(y_minimum),
        "f_min": float(f_minimum),
        "abs_f_min": float(abs(f_minimum)),
        "y_minus": float(y_minus) if np.isfinite(y_minus) else np.nan,
        "y_plus": float(y_plus) if np.isfinite(y_plus) else np.nan,
        "width": float(width) if np.isfinite(width) else np.nan,
        "fp_minus": float(fp_minus) if np.isfinite(fp_minus) else np.nan,
        "fp_plus": float(fp_plus) if np.isfinite(fp_plus) else np.nan,
        "gamma_minus_over_schw": float(gamma_minus_over_schw) if np.isfinite(gamma_minus_over_schw) else np.nan,
        "gamma_plus_over_schw": float(gamma_plus_over_schw) if np.isfinite(gamma_plus_over_schw) else np.nan,
    }


def fit_model_results(rows, window_name: str, eps_min=None, eps_max=None):
    """
    Ajusta leyes de escala para un subconjunto de filas.
    """
    subset = rows

    if eps_min is not None and eps_max is not None:
        subset = [
            row for row in rows
            if np.isfinite(row["eps"]) and eps_min <= row["eps"] <= eps_max
        ]

    eps = np.array([row["eps"] for row in subset], dtype=float)
    width = np.array([row["width"] for row in subset], dtype=float)
    gamma = np.array([row["gamma_minus_over_schw"] for row in subset], dtype=float)
    abs_fmin = np.array([row["abs_f_min"] for row in subset], dtype=float)

    fits = [
        fit_power_law(eps, width, "width"),
        fit_power_law(eps, gamma, "gamma_minus_over_schw"),
        fit_power_law(eps, abs_fmin, "abs_f_min"),
    ]

    for fit in fits:
        fit["fit_window"] = window_name
        fit["eps_min"] = eps_min if eps_min is not None else np.nan
        fit["eps_max"] = eps_max if eps_max is not None else np.nan

    # Relación gamma vs width.
    gamma_width_fit = fit_power_law(width, gamma, "gamma_vs_width")
    gamma_width_fit["fit_window"] = window_name
    gamma_width_fit["eps_min"] = eps_min if eps_min is not None else np.nan
    gamma_width_fit["eps_max"] = eps_max if eps_max is not None else np.nan

    fits.append(gamma_width_fit)

    return fits


# ============================================================
# GUARDADO CSV
# ============================================================

def save_results_csv(results, filename: Path):
    """
    Guarda resultados por caso.
    """
    fieldnames = [
        "model",
        "kind",
        "param_name",
        "description",
        "double_side",
        "pcrit",
        "ycrit",
        "fcrit",
        "eps",
        "param",
        "y_min",
        "f_min",
        "abs_f_min",
        "y_minus",
        "y_plus",
        "width",
        "fp_minus",
        "fp_plus",
        "gamma_minus_over_schw",
        "gamma_plus_over_schw",
    ]

    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for row in results:
            writer.writerow(row)

    print(f"\nResultados guardados en: {filename.resolve()}")


def save_fits_csv(fits, filename: Path):
    """
    Guarda ajustes.
    """
    fieldnames = [
        "model",
        "kind",
        "param_name",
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
            writer.writerow(row)

    print(f"Ajustes guardados en: {filename.resolve()}")


# ============================================================
# GRÁFICAS
# ============================================================

def plot_model_scaling(model_name: str, rows, fits):
    """
    Dibuja ajustes log-log de width, gamma y fmin para un modelo.
    """
    eps = np.array([row["eps"] for row in rows], dtype=float)

    data_map = {
        "width": (
            np.array([row["width"] for row in rows], dtype=float),
            r"$r_+-r_-$",
            0.5,
            r"referencia $p=1/2$",
        ),
        "gamma_minus_over_schw": (
            np.array([row["gamma_minus_over_schw"] for row in rows], dtype=float),
            r"$\gamma_-/\gamma_{\rm Schw}$",
            0.5,
            r"referencia $p=1/2$",
        ),
        "abs_f_min": (
            np.array([row["abs_f_min"] for row in rows], dtype=float),
            r"$|f_{\min}|$",
            1.0,
            r"referencia $p=1$",
        ),
    }

    fit_map = {
        fit["label"]: fit
        for fit in fits
        if fit["fit_window"] == "close"
    }

    for label, (y, ylabel, ref_power, ref_label) in data_map.items():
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
        y_ref = y_line[0] * (x_line / x_line[0]) ** ref_power

        plt.figure(figsize=(10, 6))
        plt.loglog(x_plot, y_plot, "o", label="datos")
        plt.loglog(
            x_line,
            y_line,
            "--",
            label=rf"ajuste close: $p={fit['p']:.5f}$, $R^2={fit['r2']:.6f}$"
        )
        plt.loglog(x_line, y_ref, ":", label=ref_label)

        plt.xlabel(r"$\epsilon$")
        plt.ylabel(ylabel)
        plt.title(f"Paso 10 - {model_name}: {label}")
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()


def plot_exponent_summary(all_fits):
    """
    Dibuja resumen de exponentes close por modelo.
    """
    close_fits = [
        fit for fit in all_fits
        if fit["fit_window"] == "close"
        and fit["label"] in ["width", "gamma_minus_over_schw", "abs_f_min"]
    ]

    models = []
    for fit in close_fits:
        if fit["model"] not in models:
            models.append(fit["model"])

    labels = ["width", "gamma_minus_over_schw", "abs_f_min"]

    x = np.arange(len(models))
    bar_width = 0.25

    plt.figure(figsize=(13, 6))

    for j, label in enumerate(labels):
        values = []

        for model in models:
            match = [
                fit for fit in close_fits
                if fit["model"] == model and fit["label"] == label
            ]

            if match:
                values.append(match[0]["p"])
            else:
                values.append(np.nan)

        plt.bar(x + (j - 1) * bar_width, values, bar_width, label=label)

    plt.axhline(0.5, linestyle="--", label="referencia 1/2")
    plt.axhline(1.0, linestyle=":", label="referencia 1")

    plt.xticks(x, models, rotation=25, ha="right")
    plt.ylabel("exponente crítico p")
    plt.title("Paso 10 - Exponentes críticos: modelo α frente a modelos conocidos")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# REPORTES
# ============================================================

def print_model_header(model, pcrit, ycrit, fcrit):
    """
    Imprime cabecera de modelo.
    """
    print("\n============================================================")
    print(f"MODELO: {model['name']}")
    print("============================================================")
    print(f"Tipo                       = {model['kind']}")
    print(f"Parámetro                  = {model['param_name']}")
    print(f"Rama doble horizonte       = {model['double_side']}")
    print(f"Descripción                = {model['description']}")
    print("------------------------------------------------------------")
    print(f"pcrit                      = {pcrit:.12e}")
    print(f"ycrit = rcrit/r_s          = {ycrit:.12e}")
    print(f"fcrit                      = {fcrit:.12e}")
    print("============================================================")


def print_rows_table(rows):
    """
    Imprime tabla compacta de casos.
    """
    print("\n------------------------------------------------------------")
    print("Rama de doble horizonte")
    print("------------------------------------------------------------")
    print(
        f"{'eps':>12s} | "
        f"{'param':>14s} | "
        f"{'fmin':>12s} | "
        f"{'width':>12s} | "
        f"{'gamma-/Schw':>14s}"
    )
    print("-" * 78)

    for row in rows:
        print(
            f"{row['eps']:12.3e} | "
            f"{row['param']:14.8e} | "
            f"{row['f_min']:12.3e} | "
            f"{row['width']:12.3e} | "
            f"{row['gamma_minus_over_schw']:14.3e}"
        )


def print_fits_table(model_name: str, fits):
    """
    Imprime ajustes de un modelo.
    """
    print("\n------------------------------------------------------------")
    print(f"AJUSTES: {model_name}")
    print("------------------------------------------------------------")
    print(
        f"{'ventana':12s} | "
        f"{'magnitud':28s} | "
        f"{'p':>10s} | "
        f"{'R^2':>10s} | "
        f"{'N':>4s}"
    )
    print("-" * 82)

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
    Interpretación global.
    """
    close_fits = [
        fit for fit in all_fits
        if fit["fit_window"] == "close"
    ]

    models = sorted(set(fit["model"] for fit in close_fits))

    print("\n============================================================")
    print("LECTURA GLOBAL DEL PASO 10")
    print("============================================================")
    print("Criterio esperado para una raíz doble extremal genérica:")
    print("    width        -> p ≈ 0.5")
    print("    gamma_-      -> p ≈ 0.5")
    print("    |f_min|      -> p ≈ 1.0")
    print("------------------------------------------------------------")

    ok_count = 0

    for model in models:
        fits_m = [fit for fit in close_fits if fit["model"] == model]
        fmap = {fit["label"]: fit for fit in fits_m}

        p_width = fmap.get("width", {}).get("p", np.nan)
        p_gamma = fmap.get("gamma_minus_over_schw", {}).get("p", np.nan)
        p_fmin = fmap.get("abs_f_min", {}).get("p", np.nan)

        width_ok = np.isfinite(p_width) and abs(p_width - 0.5) < 0.08
        gamma_ok = np.isfinite(p_gamma) and abs(p_gamma - 0.5) < 0.10
        fmin_ok = np.isfinite(p_fmin) and abs(p_fmin - 1.0) < 0.08

        ok = width_ok and gamma_ok and fmin_ok

        if ok:
            ok_count += 1

        print(
            f"{model:30s} | "
            f"p_width={p_width:9.6f} | "
            f"p_gamma={p_gamma:9.6f} | "
            f"p_fmin={p_fmin:9.6f} | "
            f"OK={ok}"
        )

    print("------------------------------------------------------------")
    print(f"Modelos compatibles = {ok_count}/{len(models)}")

    if ok_count == len(models):
        print("Resultado:")
        print("    La ley de escala p≈1/2 para width y gamma no es exclusiva")
        print("    del modelo alpha. Es la firma genérica de la apertura")
        print("    de una raíz doble extremal.")
        print("")
        print("Lectura para el modelo alpha:")
        print("    El valor diferencial del modelo no está en el exponente 1/2")
        print("    por sí solo, sino en el mecanismo que produce la frontera:")
        print("    regularización activada por curvatura, exterior Schwarzschild")
        print("    exacto, masa efectiva cúbica y núcleo de Sitter emergente.")
    else:
        print("Resultado mixto:")
        print("    Algún modelo no sigue la ley esperada. Hay que revisar")
        print("    el bracket crítico, la definición de epsilon o la búsqueda")
        print("    de raíces.")

    print("------------------------------------------------------------")
    print("Conclusión prudente:")
    print("    Si el alpha comparte la ley universal con RN/Hayward/Bardeen,")
    print("    entonces el exponente crítico no es nuevo. Lo interesante")
    print("    pasa a ser la realización geométrica concreta del mecanismo alpha.")
    print("============================================================\n")


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

if __name__ == "__main__":

    print("\n============================================================")
    print("COSMOGÉNESIS ALPHA - PASO 10")
    print("COMPARACIÓN CON MODELOS REGULARES CONOCIDOS")
    print("============================================================")
    print("Unidades: y = r/r_s")
    print("Gamma normalizada: gamma/gamma_Schw = |df/dy|")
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

    windows = [
        ("global", None, None),
        ("close", 1e-6, 1e-3),
        ("medium", 1e-5, 1e-2),
        ("wide", 1e-4, 1e-1),
    ]

    all_results = []
    all_fits = []

    for model in MODELS:
        name = model["name"]
        func = model["func"]
        bracket = model["bracket"]

        print(f"\n>>> Analizando modelo: {name}")

        try:
            pcrit, ycrit, fcrit = refine_critical_parameter(
                func,
                bracket[0],
                bracket[1],
                tol_p=1e-13
            )
        except Exception as exc:
            print(f"[ERROR] No se pudo refinar crítico para {name}: {exc}")
            continue

        print_model_header(model, pcrit, ycrit, fcrit)

        model_rows = []

        for eps in eps_values:
            row = analyze_model_case(
                model,
                pcrit,
                ycrit,
                fcrit,
                eps
            )

            model_rows.append(row)
            all_results.append(row)

            print(
                f"eps={eps:.3e} | "
                f"param={row['param']:.12e} | "
                f"fmin={row['f_min']:+.3e} | "
                f"width={row['width']:.3e} | "
                f"gamma-/Schw={row['gamma_minus_over_schw']:.3e}"
            )

        print_rows_table(model_rows)

        model_fits = []

        for window_name, eps_min, eps_max in windows:
            fits = fit_model_results(
                model_rows,
                window_name,
                eps_min,
                eps_max
            )

            for fit in fits:
                fit["model"] = name
                fit["kind"] = model["kind"]
                fit["param_name"] = model["param_name"]

            model_fits.extend(fits)
            all_fits.extend(fits)

        print_fits_table(name, model_fits)

        if MAKE_PLOTS:
            plot_model_scaling(name, model_rows, model_fits)

    save_results_csv(all_results, OUTPUT_RESULTS_CSV)
    save_fits_csv(all_fits, OUTPUT_FITS_CSV)

    if MAKE_PLOTS:
        plot_exponent_summary(all_fits)

    print_global_interpretation(all_fits)