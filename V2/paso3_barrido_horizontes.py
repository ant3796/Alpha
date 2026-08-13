import numpy as np
import matplotlib.pyplot as plt
import csv

# ============================================================
# COSMOGÉNESIS ALPHA
# PASO 3 - BARRIDO PARAMÉTRICO DE HORIZONTES
# ============================================================
#
# Objetivo:
#   Explorar si el horizonte interno r_- es inevitable o depende
#   de los parámetros del modelo alpha maduro.
#
# Barrimos:
#   - k      : controla la escala crítica de curvatura
#   - Delta  : controla la anchura de transición en x = K/K_alpha
#   - xi     : controla la intensidad del núcleo regular
#
# Para cada combinación:
#   1. Calculamos f_alpha(r).
#   2. Buscamos horizontes reales f_alpha(r)=0.
#   3. Clasificamos:
#        0 horizontes -> horizonless
#        1 horizonte  -> caso candidato interesante
#        2 horizontes -> agujero negro regular con horizonte interno
#        >2           -> caso exótico
#   4. Calculamos:
#        r_-/r_s
#        r_+/r_s
#        kappa_-
#        kappa_+
#        anchura atrapada = r_+ - r_-
#
# Importante:
#   Este script es de diagnóstico. No demuestra estabilidad dinámica.
#   Sirve para encontrar regiones prometedoras del espacio paramétrico.
# ============================================================


# ============================================================
# CONSTANTES
# ============================================================

G = 6.67430e-11
c = 299792458.0
M_sun = 1.98847e30

M = 10.0 * M_sun


# ============================================================
# FUNCIONES BASE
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
    Umbral crítico alpha.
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
    """
    return 6.0 * s**5 - 15.0 * s**4 + 10.0 * s**3


def chi_delta_from_x(x, Delta: float):
    """
    Función de transición C2 por tramos.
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
    x(r)=K_sch/K_alpha=(L_alpha/r)^6.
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
    f_alpha(r)=1-r_s*mu_alpha(r)/r.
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


def numerical_derivative(func, x: float, dx: float):
    """
    Derivada numérica centrada.
    """
    return (func(x + dx) - func(x - dx)) / (2.0 * dx)


# ============================================================
# BÚSQUEDA DE RAÍCES
# ============================================================

def bisection_root(func, a: float, b: float, tol: float = 1e-11, max_iter: int = 200):
    """
    Raíz por bisección.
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

        if fa * fm <= 0:
            right = mid
            fb = fm
        else:
            left = mid
            fa = fm

    return 0.5 * (left + right)


def find_horizons_for_params(M: float, k: float, Delta: float, xi: float):
    """
    Busca horizontes para una combinación concreta de parámetros.
    """
    rs = r_s(M)

    r_min = 1e-6 * rs
    r_max = 3.0 * rs

    # Malla mixta para no perdernos raíces cerca del horizonte.
    r_log = np.logspace(np.log10(r_min), np.log10(r_max), 8000)
    r_lin = np.linspace(0.6 * rs, 1.2 * rs, 14000)

    r_grid = np.unique(np.sort(np.concatenate([r_log, r_lin])))

    try:
        f_grid = f_alpha(M, r_grid, k, Delta, xi)
    except FloatingPointError:
        return []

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

    # r_s exacto si procede.
    if abs(f_scalar(rs)) < 1e-8:
        roots.append(rs)

    roots = sorted(roots)

    # Limpieza de duplicados.
    clean = []
    for root in roots:
        if not clean:
            clean.append(root)
        else:
            if abs(root - clean[-1]) > 1e-5 * rs:
                clean.append(root)

    return clean


def summarize_case(M: float, k: float, Delta: float, xi: float):
    """
    Devuelve un diccionario resumen para una combinación paramétrica.
    """
    rs = r_s(M)
    La = L_alpha(M, k)
    Lam = Lambda_eff(M, k, xi)

    horizons = find_horizons_for_params(M, k, Delta, xi)
    n_h = len(horizons)

    result = {
        "k": k,
        "Delta": Delta,
        "xi": xi,
        "L_alpha_over_rs": La / rs,
        "Lambda_eff": Lam,
        "num_horizons": n_h,
        "r_minus_over_rs": np.nan,
        "r_plus_over_rs": np.nan,
        "kappa_minus": np.nan,
        "kappa_plus": np.nan,
        "trapped_width_over_rs": np.nan,
    }

    def f_scalar(r):
        return f_alpha(M, r, k, Delta, xi)

    dx = 1e-6 * rs

    if n_h == 1:
        h = horizons[0]
        fp = numerical_derivative(f_scalar, h, dx)
        kappa = 0.5 * c**2 * abs(fp)

        result["r_plus_over_rs"] = h / rs
        result["kappa_plus"] = kappa

    elif n_h >= 2:
        r_minus = horizons[0]
        r_plus = horizons[-1]

        fp_minus = numerical_derivative(f_scalar, r_minus, dx)
        fp_plus = numerical_derivative(f_scalar, r_plus, dx)

        result["r_minus_over_rs"] = r_minus / rs
        result["r_plus_over_rs"] = r_plus / rs
        result["kappa_minus"] = 0.5 * c**2 * abs(fp_minus)
        result["kappa_plus"] = 0.5 * c**2 * abs(fp_plus)
        result["trapped_width_over_rs"] = (r_plus - r_minus) / rs

    return result


# ============================================================
# BARRIDO
# ============================================================

def run_parameter_sweep():
    """
    Ejecuta el barrido paramétrico.
    """
    # Rango razonable inicial.
    # No lo hacemos gigantesco para que corra rápido.
    k_values = np.linspace(2.0, 80.0, 40)
    Delta_values = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    xi_values = np.array([0.25, 0.5, 1.0, 2.0, 4.0])

    results = []

    total = len(k_values) * len(Delta_values) * len(xi_values)
    count = 0

    print("\n============================================================")
    print("COSMOGÉNESIS ALPHA - PASO 3")
    print("BARRIDO PARAMÉTRICO DE HORIZONTES")
    print("============================================================")
    print(f"Total de casos a evaluar: {total}")
    print("============================================================\n")

    for xi in xi_values:
        for Delta in Delta_values:
            for k in k_values:
                count += 1

                result = summarize_case(M, k, Delta, xi)
                results.append(result)

                print(
                    f"[{count:04d}/{total}] "
                    f"k={k:7.3f} | Delta={Delta:5.2f} | xi={xi:5.2f} | "
                    f"N_h={result['num_horizons']} | "
                    f"L/rs={result['L_alpha_over_rs']:.4f} | "
                    f"r-={result['r_minus_over_rs']:.6f} | "
                    f"r+={result['r_plus_over_rs']:.6f} | "
                    f"width={result['trapped_width_over_rs']:.6f}"
                )

    return results, k_values, Delta_values, xi_values


# ============================================================
# GUARDADO CSV
# ============================================================

def save_results_csv(results, filename="paso3_barrido_horizontes_resultados.csv"):
    """
    Guarda los resultados en CSV.
    """
    fieldnames = [
        "k",
        "Delta",
        "xi",
        "L_alpha_over_rs",
        "Lambda_eff",
        "num_horizons",
        "r_minus_over_rs",
        "r_plus_over_rs",
        "kappa_minus",
        "kappa_plus",
        "trapped_width_over_rs",
    ]

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in results:
            writer.writerow(row)

    print(f"\nResultados guardados en: {filename}\n")


# ============================================================
# RESUMEN CONSOLA
# ============================================================

def print_summary(results):
    """
    Imprime un resumen estadístico de los casos encontrados.
    """
    counts = {}

    for row in results:
        n = row["num_horizons"]
        counts[n] = counts.get(n, 0) + 1

    print("\n============================================================")
    print("RESUMEN DEL BARRIDO")
    print("============================================================")

    for n in sorted(counts.keys()):
        print(f"Casos con {n} horizontes: {counts[n]}")

    print("------------------------------------------------------------")

    one_h = [r for r in results if r["num_horizons"] == 1]
    zero_h = [r for r in results if r["num_horizons"] == 0]
    two_h = [r for r in results if r["num_horizons"] == 2]

    if zero_h:
        print("\nCASOS SIN HORIZONTES DETECTADOS:")
        for r in zero_h[:10]:
            print(
                f"k={r['k']:.3f}, Delta={r['Delta']:.3f}, xi={r['xi']:.3f}, "
                f"L/rs={r['L_alpha_over_rs']:.6f}"
            )

    if one_h:
        print("\nCASOS CON UN SOLO HORIZONTE:")
        for r in one_h[:10]:
            print(
                f"k={r['k']:.3f}, Delta={r['Delta']:.3f}, xi={r['xi']:.3f}, "
                f"L/rs={r['L_alpha_over_rs']:.6f}, "
                f"r+/rs={r['r_plus_over_rs']:.6f}"
            )

    if two_h:
        print("\nMEJORES CASOS DE DOBLE HORIZONTE SEGÚN MENOR KAPPA INTERNA:")
        two_sorted = sorted(
            two_h,
            key=lambda row: row["kappa_minus"] if np.isfinite(row["kappa_minus"]) else np.inf
        )

        for r in two_sorted[:10]:
            print(
                f"k={r['k']:.3f}, Delta={r['Delta']:.3f}, xi={r['xi']:.3f}, "
                f"r-/rs={r['r_minus_over_rs']:.6f}, "
                f"r+/rs={r['r_plus_over_rs']:.6f}, "
                f"width={r['trapped_width_over_rs']:.6f}, "
                f"kappa-={r['kappa_minus']:.6e}"
            )

    print("============================================================\n")


# ============================================================
# GRÁFICAS
# ============================================================

def plot_horizon_count_maps(results, k_values, Delta_values, xi_values):
    """
    Genera mapas 2D de número de horizontes para cada xi.
    Ejes:
        x = k
        y = Delta
    Color:
        número de horizontes
    """
    for xi in xi_values:
        grid = np.full((len(Delta_values), len(k_values)), np.nan)

        for row in results:
            if abs(row["xi"] - xi) > 1e-12:
                continue

            k_idx = np.argmin(np.abs(k_values - row["k"]))
            d_idx = np.argmin(np.abs(Delta_values - row["Delta"]))

            grid[d_idx, k_idx] = row["num_horizons"]

        plt.figure(figsize=(10, 6))
        im = plt.imshow(
            grid,
            origin="lower",
            aspect="auto",
            extent=[
                np.min(k_values),
                np.max(k_values),
                np.min(Delta_values),
                np.max(Delta_values),
            ],
            interpolation="nearest"
        )

        plt.colorbar(im, label="Número de horizontes")
        plt.xlabel("k")
        plt.ylabel(r"$\Delta$")
        plt.title(rf"Mapa de horizontes para $\xi={xi}$")
        plt.tight_layout()
        plt.show()


def plot_rminus_maps(results, k_values, Delta_values, xi_values):
    """
    Mapas de r_-/r_s para los casos con doble horizonte.
    """
    for xi in xi_values:
        grid = np.full((len(Delta_values), len(k_values)), np.nan)

        for row in results:
            if abs(row["xi"] - xi) > 1e-12:
                continue

            if row["num_horizons"] < 2:
                continue

            k_idx = np.argmin(np.abs(k_values - row["k"]))
            d_idx = np.argmin(np.abs(Delta_values - row["Delta"]))

            grid[d_idx, k_idx] = row["r_minus_over_rs"]

        plt.figure(figsize=(10, 6))
        im = plt.imshow(
            grid,
            origin="lower",
            aspect="auto",
            extent=[
                np.min(k_values),
                np.max(k_values),
                np.min(Delta_values),
                np.max(Delta_values),
            ],
            interpolation="nearest"
        )

        plt.colorbar(im, label=r"$r_-/r_s$")
        plt.xlabel("k")
        plt.ylabel(r"$\Delta$")
        plt.title(rf"Posición del horizonte interno para $\xi={xi}$")
        plt.tight_layout()
        plt.show()


def plot_kappa_minus_maps(results, k_values, Delta_values, xi_values):
    """
    Mapas de log10(kappa_-) para casos con doble horizonte.
    """
    for xi in xi_values:
        grid = np.full((len(Delta_values), len(k_values)), np.nan)

        for row in results:
            if abs(row["xi"] - xi) > 1e-12:
                continue

            if row["num_horizons"] < 2:
                continue

            if not np.isfinite(row["kappa_minus"]) or row["kappa_minus"] <= 0:
                continue

            k_idx = np.argmin(np.abs(k_values - row["k"]))
            d_idx = np.argmin(np.abs(Delta_values - row["Delta"]))

            grid[d_idx, k_idx] = np.log10(row["kappa_minus"])

        plt.figure(figsize=(10, 6))
        im = plt.imshow(
            grid,
            origin="lower",
            aspect="auto",
            extent=[
                np.min(k_values),
                np.max(k_values),
                np.min(Delta_values),
                np.max(Delta_values),
            ],
            interpolation="nearest"
        )

        plt.colorbar(im, label=r"$\log_{10}(\kappa_-)$")
        plt.xlabel("k")
        plt.ylabel(r"$\Delta$")
        plt.title(rf"Gravedad superficial interna para $\xi={xi}$")
        plt.tight_layout()
        plt.show()


def plot_width_maps(results, k_values, Delta_values, xi_values):
    """
    Mapas de anchura atrapada normalizada.
    """
    for xi in xi_values:
        grid = np.full((len(Delta_values), len(k_values)), np.nan)

        for row in results:
            if abs(row["xi"] - xi) > 1e-12:
                continue

            if row["num_horizons"] < 2:
                continue

            k_idx = np.argmin(np.abs(k_values - row["k"]))
            d_idx = np.argmin(np.abs(Delta_values - row["Delta"]))

            grid[d_idx, k_idx] = row["trapped_width_over_rs"]

        plt.figure(figsize=(10, 6))
        im = plt.imshow(
            grid,
            origin="lower",
            aspect="auto",
            extent=[
                np.min(k_values),
                np.max(k_values),
                np.min(Delta_values),
                np.max(Delta_values),
            ],
            interpolation="nearest"
        )

        plt.colorbar(im, label=r"$(r_+-r_-)/r_s$")
        plt.xlabel("k")
        plt.ylabel(r"$\Delta$")
        plt.title(rf"Anchura de región atrapada para $\xi={xi}$")
        plt.tight_layout()
        plt.show()


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":
    results, k_values, Delta_values, xi_values = run_parameter_sweep()

    save_results_csv(results)
    print_summary(results)

    plot_horizon_count_maps(results, k_values, Delta_values, xi_values)
    plot_rminus_maps(results, k_values, Delta_values, xi_values)
    plot_kappa_minus_maps(results, k_values, Delta_values, xi_values)
    plot_width_maps(results, k_values, Delta_values, xi_values)