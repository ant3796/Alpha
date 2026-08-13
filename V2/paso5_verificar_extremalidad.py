import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# COSMOGÉNESIS ALPHA
# PASO 5 - VERIFICACIÓN DE EXTREMALIDAD EN LA FRONTERA CRÍTICA
# ============================================================
#
# Objetivo:
#   Comprobar que los puntos críticos encontrados en el Paso 4
#   son realmente configuraciones extremales/degenaradas.
#
# Una configuración crítica debe cumplir aproximadamente:
#
#       f(rcrit)  ≈ 0
#       f'(rcrit) ≈ 0
#       f''(rcrit) > 0
#
# Si esto se cumple, el horizonte crítico es una raíz doble:
#
#       r_- = r_+
#
# y separa causalmente:
#
#       rama horizonless  <->  rama doble horizonte
#
# ============================================================


# ============================================================
# CONSTANTES
# ============================================================

G = 6.67430e-11
c = 299792458.0
M_sun = 1.98847e30

M = 10.0 * M_sun


# ============================================================
# FUNCIONES BASE DEL MODELO ALPHA MADURO
# ============================================================

def r_s(M: float) -> float:
    """
    Radio de Schwarzschild.
    """
    return 2.0 * G * M / c**2


def rho_mean(M: float, r: float) -> float:
    """
    Densidad media dentro de una esfera de radio r.
    """
    return 3.0 * M / (4.0 * np.pi * r**3)


def K_alpha(M: float, k: float) -> float:
    """
    Escala crítica de curvatura alpha.
    """
    rs = r_s(M)
    rho_h = rho_mean(M, rs)
    rho_a = k * rho_h

    return (G**2 / c**4) * rho_a**2


def L_alpha(M: float, k: float) -> float:
    """
    Escala L_alpha definida por x=(L_alpha/r)^6.
    """
    Ka = K_alpha(M, k)

    return (48.0 * G**2 * M**2 / (c**4 * Ka)) ** (1.0 / 6.0)


def Lambda_eff(M: float, k: float, xi: float) -> float:
    """
    Constante cosmológica efectiva del núcleo alpha.
    """
    La = L_alpha(M, k)

    return 6.0 * G * M * xi / (c**2 * La**3)


def smoothstep_c2(s):
    """
    Smoothstep quíntico C2.

    Es C2 porque la función, su primera derivada y su segunda derivada
    son continuas en los extremos de la transición.
    """
    return 6.0 * s**5 - 15.0 * s**4 + 10.0 * s**3


def chi_delta_from_x(x, Delta: float):
    """
    Función de transición C2 por tramos.

    chi=0         para x <= 1
    chi=smooth    para 1 < x < 1+Delta
    chi=1         para x >= 1+Delta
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
    x(r)=K_Sch/K_alpha=(L_alpha/r)^6.
    """
    La = L_alpha(M, k)
    r = np.asarray(r, dtype=float)

    return (La / r) ** 6


def mu_alpha(M: float, r, k: float, Delta: float, xi: float):
    """
    Perfil de masa efectiva regularizada.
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

def derivative_first(func, x: float, h: float) -> float:
    """
    Primera derivada numérica centrada de orden O(h^2).
    """
    return (func(x + h) - func(x - h)) / (2.0 * h)


def derivative_second(func, x: float, h: float) -> float:
    """
    Segunda derivada numérica centrada de orden O(h^2).
    """
    return (func(x + h) - 2.0 * func(x) + func(x - h)) / (h**2)


def derivative_first_5point(func, x: float, h: float) -> float:
    """
    Primera derivada con stencil de 5 puntos, orden O(h^4).

    f'(x) ≈ [-f(x+2h)+8f(x+h)-8f(x-h)+f(x-2h)]/(12h)
    """
    return (
        -func(x + 2.0 * h)
        + 8.0 * func(x + h)
        - 8.0 * func(x - h)
        + func(x - 2.0 * h)
    ) / (12.0 * h)


def derivative_second_5point(func, x: float, h: float) -> float:
    """
    Segunda derivada con stencil de 5 puntos, orden O(h^4).

    f''(x) ≈ [-f(x+2h)+16f(x+h)-30f(x)+16f(x-h)-f(x-2h)]/(12h^2)
    """
    return (
        -func(x + 2.0 * h)
        + 16.0 * func(x + h)
        - 30.0 * func(x)
        + 16.0 * func(x - h)
        - func(x - 2.0 * h)
    ) / (12.0 * h**2)


# ============================================================
# BÚSQUEDA DE MÍNIMO
# ============================================================

def find_minimum_f(M: float, k: float, Delta: float, xi: float):
    """
    Encuentra numéricamente el mínimo de f_alpha(r).

    Devuelve:
        r_min, f_min
    """
    rs = r_s(M)
    La = L_alpha(M, k)

    r_lower = 1e-5 * rs
    r_upper = max(4.0 * rs, 3.0 * La)

    # Malla mixta para detectar bien mínimos cerca de r_s, L_alpha o interior.
    r_log = np.logspace(np.log10(r_lower), np.log10(r_upper), 25000)
    r_lin_rs = np.linspace(0.4 * rs, 1.6 * rs, 35000)
    r_lin_La = np.linspace(0.4 * La, 1.6 * La, 35000)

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

    # Refinamiento local alrededor del mínimo detectado.
    i0 = max(0, idx - 50)
    i1 = min(len(r_grid) - 1, idx + 50)

    a = r_grid[i0]
    b = r_grid[i1]

    r_refined = np.linspace(a, b, 50000)
    f_refined = f_alpha(M, r_refined, k, Delta, xi)

    idx2 = np.nanargmin(f_refined)

    return r_refined[idx2], f_refined[idx2]


# ============================================================
# BÚSQUEDA DE HORIZONTES PARA COMPARAR SUB/SUPERCRÍTICO
# ============================================================

def bisection_root(func, a: float, b: float, tol: float = 1e-12, max_iter: int = 200):
    """
    Busca raíz por bisección en un intervalo con cambio de signo.
    """
    fa = func(a)
    fb = func(b)

    if abs(fa) < tol:
        return a

    if abs(fb) < tol:
        return b

    if fa * fb > 0:
        raise ValueError("No hay cambio de signo en el intervalo.")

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
    Busca raíces de f_alpha(r)=0.
    """
    rs = r_s(M)
    La = L_alpha(M, k)

    r_min = 1e-6 * rs
    r_max = max(4.0 * rs, 3.0 * La)

    r_log = np.logspace(np.log10(r_min), np.log10(r_max), 20000)
    r_lin_rs = np.linspace(0.4 * rs, 1.6 * rs, 30000)
    r_lin_La = np.linspace(0.4 * La, 1.6 * La, 30000)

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

        if abs(f1) < 1e-10:
            roots.append(r_grid[i])

        if f1 * f2 < 0.0:
            try:
                root = bisection_root(f_scalar, r_grid[i], r_grid[i + 1])
                roots.append(root)
            except Exception:
                pass

    # Limpieza de duplicados.
    roots = sorted(roots)

    clean = []
    for root in roots:
        if not clean:
            clean.append(root)
        else:
            if abs(root - clean[-1]) > 1e-5 * rs:
                clean.append(root)

    return clean


# ============================================================
# ANÁLISIS DE EXTREMALIDAD
# ============================================================

def analyze_critical_case(case):
    """
    Analiza un caso crítico:
        Delta, xi, kcrit, rcrit_from_step4
    """
    Delta = case["Delta"]
    xi = case["xi"]
    kcrit = case["kcrit"]
    rcrit_step4_over_rs = case["rcrit_over_rs"]

    rs = r_s(M)
    La = L_alpha(M, kcrit)
    Lam = Lambda_eff(M, kcrit, xi)

    # Recalculamos el mínimo con la malla fina del Paso 5.
    rmin, fmin = find_minimum_f(M, kcrit, Delta, xi)

    def f_scalar(r):
        return f_alpha(M, r, kcrit, Delta, xi)

    # Probamos varios pasos h para ver estabilidad numérica.
    # Usamos escalas relativas al radio de Schwarzschild.
    h_values = [
        1e-3 * rs,
        5e-4 * rs,
        1e-4 * rs,
        5e-5 * rs,
        1e-5 * rs,
        5e-6 * rs,
    ]

    derivative_rows = []

    for h in h_values:
        fp_3 = derivative_first(f_scalar, rmin, h)
        fpp_3 = derivative_second(f_scalar, rmin, h)

        fp_5 = derivative_first_5point(f_scalar, rmin, h)
        fpp_5 = derivative_second_5point(f_scalar, rmin, h)

        kappa_3 = 0.5 * c**2 * abs(fp_3)
        kappa_5 = 0.5 * c**2 * abs(fp_5)

        derivative_rows.append(
            {
                "h_over_rs": h / rs,
                "fp_3": fp_3,
                "fpp_3": fpp_3,
                "kappa_3": kappa_3,
                "fp_5": fp_5,
                "fpp_5": fpp_5,
                "kappa_5": kappa_5,
            }
        )

    result = {
        "Delta": Delta,
        "xi": xi,
        "kcrit": kcrit,
        "L_alpha_over_rs": La / rs,
        "Lambda_eff": Lam,
        "rcrit_step4_over_rs": rcrit_step4_over_rs,
        "rmin_step5_over_rs": rmin / rs,
        "fmin_step5": fmin,
        "derivatives": derivative_rows,
    }

    return result


def analyze_subcritical_critical_supercritical(case, epsilon=1e-3):
    """
    Compara un caso subcrítico, crítico y supercrítico.

    epsilon:
        variación relativa de k respecto a kcrit.
    """
    Delta = case["Delta"]
    xi = case["xi"]
    kcrit = case["kcrit"]

    scenarios = [
        ("subcrítico", kcrit * (1.0 - epsilon)),
        ("crítico", kcrit),
        ("supercrítico", kcrit * (1.0 + epsilon)),
    ]

    rows = []

    for label, k in scenarios:
        rs = r_s(M)
        La = L_alpha(M, k)

        rmin, fmin = find_minimum_f(M, k, Delta, xi)
        horizons = find_horizons(M, k, Delta, xi)

        rows.append(
            {
                "label": label,
                "k": k,
                "L_alpha_over_rs": La / rs,
                "rmin_over_rs": rmin / rs,
                "fmin": fmin,
                "num_horizons": len(horizons),
                "horizons_over_rs": [h / rs for h in horizons],
            }
        )

    return rows


# ============================================================
# GRÁFICAS
# ============================================================

def plot_critical_zoom(case, zoom_width_over_rs=0.08):
    """
    Dibuja un zoom alrededor de rcrit.
    """
    Delta = case["Delta"]
    xi = case["xi"]
    kcrit = case["kcrit"]
    rcrit_over_rs = case["rcrit_over_rs"]

    rs = r_s(M)
    rcrit = rcrit_over_rs * rs
    La = L_alpha(M, kcrit)

    r_left = max(1e-6 * rs, rcrit - zoom_width_over_rs * rs)
    r_right = rcrit + zoom_width_over_rs * rs

    r_values = np.linspace(r_left, r_right, 50000)
    f_values = f_alpha(M, r_values, kcrit, Delta, xi)

    plt.figure(figsize=(10, 6))
    plt.plot(r_values / rs, f_values, label=r"$f_\alpha(r)$")
    plt.axhline(0.0, linewidth=1.0)
    plt.axvline(rcrit_over_rs, linestyle="-.", label=r"$r_{\rm crit}$")
    plt.axvline(La / rs, linestyle=":", label=r"$L_\alpha$")
    plt.axvline(1.0, linestyle="--", label=r"$r_s$")

    plt.xlabel(r"$r/r_s$")
    plt.ylabel(r"$f_\alpha(r)$")
    plt.title(
        rf"Zoom crítico: $\Delta={Delta}$, $\xi={xi}$, "
        rf"$k_c={kcrit:.6f}$"
    )
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_subcritical_critical_supercritical(case, epsilon=1e-3, zoom_width_over_rs=0.12):
    """
    Compara visualmente subcrítico, crítico y supercrítico.
    """
    Delta = case["Delta"]
    xi = case["xi"]
    kcrit = case["kcrit"]
    rcrit_over_rs = case["rcrit_over_rs"]

    rs = r_s(M)
    rcrit = rcrit_over_rs * rs

    r_left = max(1e-6 * rs, rcrit - zoom_width_over_rs * rs)
    r_right = rcrit + zoom_width_over_rs * rs

    r_values = np.linspace(r_left, r_right, 60000)

    scenarios = [
        (r"$k=0.999\,k_c$", kcrit * (1.0 - epsilon)),
        (r"$k=k_c$", kcrit),
        (r"$k=1.001\,k_c$", kcrit * (1.0 + epsilon)),
    ]

    plt.figure(figsize=(10, 6))

    for label, k in scenarios:
        f_values = f_alpha(M, r_values, k, Delta, xi)
        plt.plot(r_values / rs, f_values, label=label)

    plt.axhline(0.0, linewidth=1.0)
    plt.axvline(rcrit_over_rs, linestyle="-.", label=r"$r_{\rm crit}$")

    plt.xlabel(r"$r/r_s$")
    plt.ylabel(r"$f_\alpha(r)$")
    plt.title(
        rf"Subcrítico / crítico / supercrítico: "
        rf"$\Delta={Delta}$, $\xi={xi}$"
    )
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# IMPRESIÓN DE RESULTADOS
# ============================================================

def print_critical_analysis(result):
    """
    Imprime el análisis de derivadas de un caso crítico.
    """
    print("\n============================================================")
    print("ANÁLISIS DE EXTREMALIDAD")
    print("============================================================")
    print(f"Delta                         = {result['Delta']:.6f}")
    print(f"xi                            = {result['xi']:.6f}")
    print(f"kcrit                         = {result['kcrit']:.12e}")
    print(f"L_alpha / r_s                 = {result['L_alpha_over_rs']:.12e}")
    print(f"Lambda_eff                    = {result['Lambda_eff']:.12e} m^-2")
    print("------------------------------------------------------------")
    print(f"rcrit/r_s Paso 4              = {result['rcrit_step4_over_rs']:.12e}")
    print(f"rmin/r_s Paso 5               = {result['rmin_step5_over_rs']:.12e}")
    print(f"fmin Paso 5                   = {result['fmin_step5']:.12e}")
    print("------------------------------------------------------------")
    print("DERIVADAS NUMÉRICAS EN rmin")
    print("------------------------------------------------------------")
    print(
        f"{'h/r_s':>12} | "
        f"{'fp 3p [1/m]':>16} | "
        f"{'fpp 3p [1/m^2]':>18} | "
        f"{'kappa 3p [m/s^2]':>20} | "
        f"{'fp 5p [1/m]':>16} | "
        f"{'fpp 5p [1/m^2]':>18} | "
        f"{'kappa 5p [m/s^2]':>20}"
    )

    for row in result["derivatives"]:
        print(
            f"{row['h_over_rs']:12.1e} | "
            f"{row['fp_3']:16.6e} | "
            f"{row['fpp_3']:18.6e} | "
            f"{row['kappa_3']:20.6e} | "
            f"{row['fp_5']:16.6e} | "
            f"{row['fpp_5']:18.6e} | "
            f"{row['kappa_5']:20.6e}"
        )

    print("============================================================")


def print_phase_comparison(rows):
    """
    Imprime comparación subcrítico/crítico/supercrítico.
    """
    print("\n============================================================")
    print("COMPARACIÓN SUBCRÍTICO / CRÍTICO / SUPERCRÍTICO")
    print("============================================================")
    print(
        f"{'rama':>14} | "
        f"{'k':>16} | "
        f"{'L/rs':>12} | "
        f"{'rmin/rs':>12} | "
        f"{'fmin':>16} | "
        f"{'N_h':>4} | "
        f"{'horizontes/r_s':>30}"
    )

    for row in rows:
        horizons_text = ", ".join([f"{h:.9f}" for h in row["horizons_over_rs"]])
        if not horizons_text:
            horizons_text = "-"

        print(
            f"{row['label']:>14} | "
            f"{row['k']:16.9f} | "
            f"{row['L_alpha_over_rs']:12.9f} | "
            f"{row['rmin_over_rs']:12.9f} | "
            f"{row['fmin']:16.6e} | "
            f"{row['num_horizons']:4d} | "
            f"{horizons_text:>30}"
        )

    print("============================================================")


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":

    # Casos críticos obtenidos en el Paso 4.
    # Priorizamos el caso base Delta=1, xi=1.
    critical_cases = [
        {
            "name": "caso_base_critico",
            "Delta": 1.00,
            "xi": 1.00,
            "kcrit": 26.819101,
            "L_alpha_over_rs": 1.026648,
            "rcrit_over_rs": 0.990725,
        },
        {
            "name": "transicion_estrecha",
            "Delta": 0.50,
            "xi": 1.00,
            "kcrit": 27.849036,
            "L_alpha_over_rs": 1.013833,
            "rcrit_over_rs": 0.994925,
        },
        {
            "name": "transicion_ancha",
            "Delta": 4.00,
            "xi": 1.00,
            "kcrit": 22.473778,
            "L_alpha_over_rs": 1.088958,
            "rcrit_over_rs": 0.975434,
        },
        {
            "name": "xi_dos_delta_uno",
            "Delta": 1.00,
            "xi": 2.00,
            "kcrit": 6.883658681866,
            "L_alpha_over_rs": 1.615461578027,
            "rcrit_over_rs": 1.459289532139,
        },
    ]

    print("\n============================================================")
    print("COSMOGÉNESIS ALPHA - PASO 5")
    print("VERIFICACIÓN DE EXTREMALIDAD")
    print("============================================================")
    print(f"M/M_sun = {M / M_sun:.6f}")
    print(f"r_s     = {r_s(M):.12e} m")
    print("============================================================")

    for case in critical_cases:
        print("\n\n############################################################")
        print(f"CASO: {case['name']}")
        print("############################################################")

        analysis = analyze_critical_case(case)
        print_critical_analysis(analysis)

        phase_rows = analyze_subcritical_critical_supercritical(case, epsilon=1e-3)
        print_phase_comparison(phase_rows)

        plot_critical_zoom(case, zoom_width_over_rs=0.08)
        plot_subcritical_critical_supercritical(case, epsilon=1e-3, zoom_width_over_rs=0.12)

    print("\n============================================================")
    print("PASO 5 COMPLETADO")
    print("============================================================")
    print("Lectura esperada:")
    print("1) En el caso crítico, fmin debe estar muy cerca de 0.")
    print("2) La primera derivada debe ser muy pequeña frente a una raíz normal.")
    print("3) La segunda derivada debe ser positiva.")
    print("4) El caso subcrítico debe tener 0 horizontes.")
    print("5) El caso supercrítico debe tener 2 horizontes.")
    print("============================================================\n")