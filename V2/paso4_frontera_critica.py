import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# COSMOGÉNESIS ALPHA
# PASO 4 - FRONTERA CRÍTICA ENTRE HORIZONLESS Y DOBLE HORIZONTE
# ============================================================
#
# Objetivo:
#   Localizar la superficie crítica donde el modelo pasa de:
#
#       sin horizontes  ->  doble horizonte
#
#   El punto crítico esperado cumple:
#
#       min_r f_alpha(r) = 0
#
#   En ese caso, los dos horizontes se fusionan en un horizonte doble
#   o extremal:
#
#       r_- = r_+
#
# Importancia física:
#   Esta frontera separa configuraciones horizonless regulares de
#   agujeros negros regulares con horizonte interno.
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
# FUNCIONES BASE
# ============================================================

def r_s(M: float) -> float:
    """
    Radio de Schwarzschild.
    """
    return 2.0 * G * M / c**2


def rho_mean(M: float, r: float) -> float:
    """
    Densidad media dentro de una esfera.
    """
    return 3.0 * M / (4.0 * np.pi * r**3)


def K_alpha(M: float, k: float) -> float:
    """
    Curvatura crítica alpha.
    """
    rs = r_s(M)
    rho_h = rho_mean(M, rs)
    rho_a = k * rho_h
    return (G**2 / c**4) * rho_a**2


def L_alpha(M: float, k: float) -> float:
    """
    Escala L_alpha.
    """
    Ka = K_alpha(M, k)
    return (48.0 * G**2 * M**2 / (c**4 * Ka)) ** (1.0 / 6.0)


def Lambda_eff(M: float, k: float, xi: float) -> float:
    """
    Lambda efectiva central.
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
    x(r)=(L_alpha/r)^6.
    """
    La = L_alpha(M, k)
    r = np.asarray(r, dtype=float)
    return (La / r) ** 6


def mu_alpha(M: float, r, k: float, Delta: float, xi: float):
    """
    Perfil de masa efectiva.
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
    Función métrica regularizada.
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
# MINIMIZACIÓN DE f(r)
# ============================================================

def find_minimum_f(M: float, k: float, Delta: float, xi: float):
    """
    Encuentra de forma numérica el mínimo de f_alpha(r)
    en una región radial amplia.

    Devuelve:
        r_min,
        f_min
    """
    rs = r_s(M)
    La = L_alpha(M, k)

    # Rango amplio:
    # Incluimos desde centro profundo hasta varias veces r_s y L_alpha.
    r_lower = 1e-5 * rs
    r_upper = max(4.0 * rs, 3.0 * La)

    # Malla mixta:
    # - log para capturar centro
    # - lineal densa cerca de r_s y L_alpha
    r_log = np.logspace(np.log10(r_lower), np.log10(r_upper), 20000)

    r_lin_1 = np.linspace(0.5 * rs, 1.5 * rs, 25000)
    r_lin_2 = np.linspace(0.5 * La, 1.5 * La, 25000)

    r_grid = np.unique(
        np.sort(
            np.concatenate(
                [
                    r_log,
                    r_lin_1,
                    r_lin_2,
                ]
            )
        )
    )

    f_grid = f_alpha(M, r_grid, k, Delta, xi)

    idx = np.nanargmin(f_grid)

    r_min_guess = r_grid[idx]
    f_min_guess = f_grid[idx]

    # Refinamiento local alrededor del mínimo.
    i0 = max(0, idx - 20)
    i1 = min(len(r_grid) - 1, idx + 20)

    a = r_grid[i0]
    b = r_grid[i1]

    r_refined = np.linspace(a, b, 20000)
    f_refined = f_alpha(M, r_refined, k, Delta, xi)

    idx2 = np.nanargmin(f_refined)

    return r_refined[idx2], f_refined[idx2]


def min_f_for_k(k: float, Delta: float, xi: float):
    """
    Devuelve el mínimo de f para un k dado.
    """
    _, fmin = find_minimum_f(M, k, Delta, xi)
    return fmin


# ============================================================
# BÚSQUEDA DE FRONTERA CRÍTICA
# ============================================================

def find_critical_k_for_delta_xi(
    Delta: float,
    xi: float,
    k_min: float = 2.0,
    k_max: float = 120.0,
    n_scan: int = 120,
    tol: float = 1e-8,
):
    """
    Busca un k crítico donde min f cambia de signo.

    Si min f > 0:
        no hay horizontes.

    Si min f < 0:
        hay doble horizonte.

    En la frontera:
        min f = 0.
    """
    k_values = np.linspace(k_min, k_max, n_scan)
    fmins = []

    print("\n------------------------------------------------------------")
    print(f"Buscando frontera para Delta={Delta}, xi={xi}")
    print("------------------------------------------------------------")

    for k in k_values:
        rmin, fmin = find_minimum_f(M, k, Delta, xi)
        fmins.append(fmin)

        print(
            f"k={k:9.5f} | "
            f"L/rs={L_alpha(M, k)/r_s(M):.6f} | "
            f"r_min/rs={rmin/r_s(M):.6f} | "
            f"f_min={fmin:.8e}"
        )

    fmins = np.array(fmins)

    # Buscamos cambio de signo.
    bracket = None

    for i in range(len(k_values) - 1):
        f1 = fmins[i]
        f2 = fmins[i + 1]

        if f1 == 0.0:
            bracket = (k_values[i], k_values[i])
            break

        if f1 * f2 < 0.0:
            bracket = (k_values[i], k_values[i + 1])
            break

    if bracket is None:
        return None, k_values, fmins

    a, b = bracket

    if a == b:
        kcrit = a
    else:
        fa = min_f_for_k(a, Delta, xi)
        fb = min_f_for_k(b, Delta, xi)

        for _ in range(80):
            mid = 0.5 * (a + b)
            fm = min_f_for_k(mid, Delta, xi)

            if abs(fm) < tol or abs(b - a) < 1e-8:
                kcrit = mid
                break

            if fa * fm <= 0:
                b = mid
                fb = fm
            else:
                a = mid
                fa = fm
        else:
            kcrit = 0.5 * (a + b)

    rcrit, fcrit = find_minimum_f(M, kcrit, Delta, xi)

    result = {
        "Delta": Delta,
        "xi": xi,
        "kcrit": kcrit,
        "L_alpha_over_rs": L_alpha(M, kcrit) / r_s(M),
        "rcrit_over_rs": rcrit / r_s(M),
        "fcrit": fcrit,
        "Lambda_eff": Lambda_eff(M, kcrit, xi),
    }

    return result, k_values, fmins


# ============================================================
# GRAFICAR CASO CRÍTICO
# ============================================================

def plot_f_for_critical_case(result):
    """
    Dibuja f(r) en torno al caso crítico.
    """
    Delta = result["Delta"]
    xi = result["xi"]
    kcrit = result["kcrit"]

    rs = r_s(M)
    La = L_alpha(M, kcrit)

    r_values = np.linspace(0.4 * rs, 1.6 * max(rs, La), 50000)
    f_values = f_alpha(M, r_values, kcrit, Delta, xi)

    plt.figure(figsize=(10, 6))
    plt.plot(r_values / rs, f_values, label=r"$f_\alpha(r)$")
    plt.axhline(0.0, linewidth=1.0)
    plt.axvline(1.0, linestyle="--", label=r"$r_s$")
    plt.axvline(La / rs, linestyle=":", label=r"$L_\alpha$")
    plt.axvline(result["rcrit_over_rs"], linestyle="-.", label=r"$r_{\rm crit}$")

    plt.xlabel(r"$r/r_s$")
    plt.ylabel(r"$f_\alpha(r)$")
    plt.title(
        rf"Caso crítico: $\Delta={Delta}$, $\xi={xi}$, "
        rf"$k_c={kcrit:.6f}$"
    )
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_minf_scan(k_values, fmins, Delta, xi, result):
    """
    Dibuja min f frente a k.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(k_values, fmins, marker="o", markersize=3)
    plt.axhline(0.0, linewidth=1.0)

    if result is not None:
        plt.axvline(result["kcrit"], linestyle="--", label=rf"$k_c={result['kcrit']:.6f}$")
        plt.legend()

    plt.xlabel("k")
    plt.ylabel(r"$\min_r f_\alpha(r)$")
    plt.title(rf"Frontera horizonless/doble horizonte: $\Delta={Delta}$, $\xi={xi}$")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":

    # Elegimos varios pares interesantes.
    # Incluimos el caso base Delta=1, xi=1.
    cases = [
        (0.25, 0.25),
        (0.50, 0.25),
        (1.00, 0.25),
        (2.00, 0.25),
        (4.00, 0.25),
        (8.00, 0.25),

        (0.25, 0.50),
        (0.50, 0.50),
        (1.00, 0.50),
        (2.00, 0.50),
        (4.00, 0.50),
        (8.00, 0.50),

        (0.25, 1.00),
        (0.50, 1.00),
        (1.00, 1.00),
        (2.00, 1.00),
        (4.00, 1.00),
        (8.00, 1.00),

        (0.25, 2.00),
        (0.50, 2.00),
        (1.00, 2.00),
        (2.00, 2.00),
        (4.00, 2.00),
        (8.00, 2.00),

        (0.25, 4.00),
        (0.50, 4.00),
        (1.00, 4.00),
        (2.00, 4.00),
        (4.00, 4.00),
        (8.00, 4.00),
    ]

    critical_results = []

    print("\n============================================================")
    print("COSMOGÉNESIS ALPHA - PASO 4")
    print("FRONTERA CRÍTICA HORIZONLESS / DOBLE HORIZONTE")
    print("============================================================")

    for Delta, xi in cases:
        result, k_values, fmins = find_critical_k_for_delta_xi(
            Delta=Delta,
            xi=xi,
            k_min=2.0,
            k_max=120.0,
            n_scan=80,
            tol=1e-9,
        )

        plot_minf_scan(k_values, fmins, Delta, xi, result)

        if result is not None:
            critical_results.append(result)

            print("\n>>> FRONTERA ENCONTRADA")
            print(f"Delta           = {result['Delta']:.6f}")
            print(f"xi              = {result['xi']:.6f}")
            print(f"kcrit           = {result['kcrit']:.12e}")
            print(f"L_alpha / r_s   = {result['L_alpha_over_rs']:.12e}")
            print(f"rcrit / r_s     = {result['rcrit_over_rs']:.12e}")
            print(f"fcrit           = {result['fcrit']:.12e}")
            print(f"Lambda_eff      = {result['Lambda_eff']:.12e} m^-2")

            plot_f_for_critical_case(result)
        else:
            print("\n>>> No se encontró frontera en el rango analizado.")
            print(f"Delta={Delta}, xi={xi}")

    print("\n============================================================")
    print("RESUMEN DE FRONTERAS CRÍTICAS")
    print("============================================================")

    if not critical_results:
        print("No se encontraron fronteras críticas.")
    else:
        for r in critical_results:
            print(
                f"Delta={r['Delta']:5.2f} | "
                f"xi={r['xi']:5.2f} | "
                f"kcrit={r['kcrit']:12.6f} | "
                f"L/rs={r['L_alpha_over_rs']:.6f} | "
                f"rcrit/rs={r['rcrit_over_rs']:.6f} | "
                f"fcrit={r['fcrit']:.3e}"
            )

    print("============================================================\n")