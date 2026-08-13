import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# COSMOGÉNESIS ALPHA
# PASO 2 - CAUSALIDAD RADIAL Y HORIZONTES REALES
# ============================================================
#
# Objetivo:
#   Estudiar la estructura causal radial del modelo alpha maduro.
#
# Qué hacemos:
#
#   1. Construimos f_alpha(r).
#   2. Buscamos raíces reales de f_alpha(r)=0.
#   3. Clasificamos regiones según el signo de f(r):
#
#          f(r) > 0  -> región estática
#          f(r) < 0  -> región atrapada / interior tipo agujero negro
#
#   4. Calculamos velocidades nulas coordenadas:
#
#          dr/dt = ± c f(r)
#
#   5. Calculamos la coordenada tortuga:
#
#          r_* = ∫ dr / f(r)
#
#      evitando cruzar directamente los horizontes.
#
#   6. Estimamos la gravedad superficial:
#
#          kappa = (c^2 / 2) |f'(r_h)|
#
# Advertencia:
#   Este script estudia causalidad radial en coordenadas estáticas.
#   No construye todavía el diagrama de Penrose completo.
# ============================================================


# ============================================================
# CONSTANTES FÍSICAS
# ============================================================

G = 6.67430e-11
c = 299792458.0
M_sun = 1.98847e30

LAMBDA_OBS = 1.1056e-52


# ============================================================
# PARÁMETROS DEL MODELO
# ============================================================

M = 10.0 * M_sun
k = 30.0
Delta = 1.0
xi = 1.0


# ============================================================
# FUNCIONES BASE DEL MODELO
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
    Umbral crítico de curvatura alpha.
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


def Lambda_eff(M: float, k: float, xi: float = 1.0) -> float:
    """
    Constante cosmológica efectiva del núcleo de Sitter alpha.
    """
    La = L_alpha(M, k)

    return 6.0 * G * M * xi / (c**2 * La**3)


def H_alpha(M: float, k: float, xi: float = 1.0) -> float:
    """
    Parámetro de Hubble efectivo asociado a Lambda_eff.
    """
    Lam = Lambda_eff(M, k, xi)

    return c * np.sqrt(Lam / 3.0)


# ============================================================
# MODELO MADURO
# ============================================================

def smoothstep_c2(s):
    """
    Smoothstep quíntico C2.
    """
    return 6.0 * s**5 - 15.0 * s**4 + 10.0 * s**3


def chi_delta_from_x(x, Delta):
    """
    Transición C2 por tramos en x=K/K_alpha.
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
    Cociente x(r)=K_sch/K_alpha=(L_alpha/r)^6.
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
    Función métrica madura:

        f_alpha(r) = 1 - r_s mu_alpha(r)/r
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
    Derivada numérica centrada de una función escalar.
    """
    return (func(x + dx) - func(x - dx)) / (2.0 * dx)


# ============================================================
# BÚSQUEDA DE HORIZONTES
# ============================================================

def bisection_root(func, a: float, b: float, tol: float = 1e-12, max_iter: int = 200):
    """
    Encuentra una raíz por bisección en un intervalo [a,b]
    donde func(a) y func(b) tienen signos opuestos.
    """
    fa = func(a)
    fb = func(b)

    if abs(fa) < tol:
        return a

    if abs(fb) < tol:
        return b

    if fa * fb > 0:
        raise ValueError("El intervalo no encierra una raíz con cambio de signo.")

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


def find_horizons(M: float, k: float, Delta: float, xi: float):
    """
    Busca raíces de f_alpha(r)=0 en el intervalo [r_min, r_max].

    Además de cambios de signo, revisa si algún punto cae muy cerca de cero.
    """
    rs = r_s(M)

    r_min = 1e-6 * rs
    r_max = 3.0 * rs

    # Usamos una malla mixta:
    # - logarítmica para el centro
    # - lineal densa cerca del horizonte
    r_log = np.logspace(np.log10(r_min), np.log10(r_max), 20000)
    r_lin = np.linspace(0.7 * rs, 1.1 * rs, 30000)

    r_grid = np.unique(np.sort(np.concatenate([r_log, r_lin])))

    f_grid = f_alpha(M, r_grid, k, Delta, xi)

    roots = []

    def f_scalar(r):
        return f_alpha(M, r, k, Delta, xi)

    # Cambios de signo.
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

    # Añadimos r_s explícitamente si f(r_s) es cero o casi cero.
    if abs(f_scalar(rs)) < 1e-9:
        roots.append(rs)

    # Limpiamos duplicados cercanos.
    roots_sorted = sorted(roots)
    clean_roots = []

    for root in roots_sorted:
        if not clean_roots:
            clean_roots.append(root)
        else:
            if abs(root - clean_roots[-1]) > 1e-6 * rs:
                clean_roots.append(root)

    return clean_roots


def classify_regions(horizons, M: float, k: float, Delta: float, xi: float):
    """
    Clasifica regiones entre horizontes según el signo de f(r).
    """
    rs = r_s(M)

    boundaries = [1e-5 * rs] + horizons + [3.0 * rs]

    regions = []

    for i in range(len(boundaries) - 1):
        a = boundaries[i]
        b = boundaries[i + 1]

        # Evitamos evaluar justo encima del horizonte.
        mid = np.sqrt(a * b) if a > 0 else 0.5 * (a + b)

        fmid = f_alpha(M, mid, k, Delta, xi)

        if fmid > 0:
            kind = "f>0: región estática"
        elif fmid < 0:
            kind = "f<0: región atrapada"
        else:
            kind = "f≈0: frontera"

        regions.append((a, b, mid, fmid, kind))

    return regions


# ============================================================
# COORDENADA TORTUGA
# ============================================================

def cumulative_trapezoid_manual(y, x):
    """
    Integral acumulada por regla del trapecio.
    Devuelve array del mismo tamaño que x, empezando en 0.
    """
    out = np.zeros_like(x, dtype=float)
    dx = np.diff(x)
    avg = 0.5 * (y[:-1] + y[1:])
    out[1:] = np.cumsum(avg * dx)
    return out


def compute_tortoise_segments(horizons, M: float, k: float, Delta: float, xi: float):
    """
    Calcula r_* por segmentos, evitando cruzar los horizontes.

        r_* = ∫ dr / f(r)

    Cerca de horizontes simples, r_* diverge logarítmicamente.
    Por eso calculamos cada región separada.
    """
    rs = r_s(M)

    eps = 1e-5 * rs

    # Segmentos relevantes:
    # centro -> r_-
    # r_- -> r_+
    # r_+ -> exterior
    points = [1e-4 * rs]

    for h in horizons:
        points.append(h - eps)
        points.append(h + eps)

    points.append(3.0 * rs)

    points = sorted([p for p in points if p > 0])

    segments = []

    for i in range(0, len(points) - 1, 2):
        a = points[i]
        b = points[i + 1]

        if b <= a:
            continue

        r_values = np.linspace(a, b, 6000)
        f_values = f_alpha(M, r_values, k, Delta, xi)

        # Evitamos zonas donde f sea demasiado pequeño.
        mask = np.abs(f_values) > 1e-8

        r_values = r_values[mask]
        f_values = f_values[mask]

        if len(r_values) < 10:
            continue

        integrand = 1.0 / f_values
        r_star = cumulative_trapezoid_manual(integrand, r_values)

        # Normalizamos para que el primer punto del segmento sea 0.
        r_star = r_star - r_star[0]

        segments.append((r_values, r_star, f_values))

    return segments


# ============================================================
# REPORTES
# ============================================================

def print_report():
    """
    Imprime reporte principal del paso 2.
    """
    rs = r_s(M)
    La = L_alpha(M, k)
    Lam = Lambda_eff(M, k, xi)
    H = H_alpha(M, k, xi)
    R_dS = np.sqrt(3.0 / Lam)

    horizons = find_horizons(M, k, Delta, xi)
    regions = classify_regions(horizons, M, k, Delta, xi)

    print("\n============================================================")
    print("COSMOGÉNESIS ALPHA - PASO 2")
    print("CAUSALIDAD RADIAL Y HORIZONTES REALES")
    print("============================================================")
    print(f"M                         = {M:.6e} kg")
    print(f"M / M_sun                 = {M / M_sun:.6e}")
    print(f"k                         = {k:.6e}")
    print(f"Delta                     = {Delta:.6e}")
    print(f"xi                        = {xi:.6e}")
    print("------------------------------------------------------------")
    print(f"r_s                       = {rs:.6e} m")
    print(f"L_alpha                   = {La:.6e} m")
    print(f"L_alpha / r_s             = {La / rs:.12e}")
    print(f"Lambda_eff                = {Lam:.6e} m^-2")
    print(f"H_alpha                   = {H:.6e} s^-1")
    print(f"R_dS                      = {R_dS:.6e} m")
    print(f"R_dS / r_s                = {R_dS / rs:.12e}")
    print("------------------------------------------------------------")
    print("HORIZONTES f_alpha(r)=0")
    print("------------------------------------------------------------")

    if not horizons:
        print("No se han encontrado horizontes en el rango analizado.")
    else:
        for idx, h in enumerate(horizons, start=1):
            label = "r_- interno" if idx == 1 and len(horizons) > 1 else ""
            if idx == len(horizons):
                label = "r_+ externo"

            f_at_h = f_alpha(M, h, k, Delta, xi)

            # Paso de derivada: pequeño respecto a r_s.
            dx = 1e-6 * rs

            def f_scalar(r):
                return f_alpha(M, r, k, Delta, xi)

            fp = numerical_derivative(f_scalar, h, dx)

            # Gravedad superficial aproximada.
            kappa = 0.5 * c**2 * abs(fp)

            # Temperatura Hawking formal asociada:
            # T = hbar kappa / (2 pi k_B c)
            # No la calculamos para no mezclar todavía demasiada física,
            # pero kappa ya da una escala de horizonte.
            print(
                f"Horizonte {idx}: {label:12s} | "
                f"r_h = {h:.12e} m | "
                f"r_h/r_s = {h / rs:.12e} | "
                f"f(r_h) = {f_at_h:.3e} | "
                f"f'(r_h) = {fp:.6e} 1/m | "
                f"kappa = {kappa:.6e} m/s^2"
            )

    print("------------------------------------------------------------")
    print("REGIONES CAUSALES SEGÚN SIGNO DE f(r)")
    print("------------------------------------------------------------")

    for a, b, mid, fmid, kind in regions:
        print(
            f"r/r_s = [{a/rs:.6e}, {b/rs:.6e}] | "
            f"punto prueba={mid/rs:.6e} | "
            f"f={fmid:.6e} | "
            f"{kind}"
        )

    print("------------------------------------------------------------")
    print("LECTURA RÁPIDA")
    print("------------------------------------------------------------")

    if len(horizons) == 1:
        print("Estructura: un único horizonte exterior.")
        print("Esto sería favorable frente a mass inflation, pero hay que verificar estabilidad dinámica.")
    elif len(horizons) == 2:
        print("Estructura: doble horizonte.")
        print("Hay una región atrapada entre r_- y r_+ y un núcleo interno estático/regular.")
        print("Esto es típico de muchos agujeros negros regulares, pero obliga a estudiar mass inflation.")
    elif len(horizons) > 2:
        print("Estructura: más de dos horizontes.")
        print("Caso exótico: habría que analizarlo con cuidado.")
    else:
        print("Estructura: sin horizontes en el rango analizado.")
        print("Podría corresponder a una configuración horizonless regular.")

    print("============================================================\n")

    return horizons


# ============================================================
# GRÁFICAS
# ============================================================

def plot_metric_function(horizons):
    """
    Dibuja f_alpha(r) y marca los horizontes encontrados.
    """
    rs = r_s(M)
    La = L_alpha(M, k)

    r_values = np.linspace(0.001 * rs, 2.0 * rs, 8000)
    f_values = f_alpha(M, r_values, k, Delta, xi)

    plt.figure(figsize=(10, 6))
    plt.plot(r_values / rs, f_values, label=r"$f_\alpha(r)$")
    plt.axhline(0.0, color="black", linewidth=1.0)

    plt.axvline(1.0, linestyle="--", label=r"$r_s$")
    plt.axvline(La / rs, linestyle=":", label=r"$L_\alpha$")

    for idx, h in enumerate(horizons, start=1):
        plt.axvline(h / rs, linestyle="-.", label=rf"$r_{idx}/r_s={h/rs:.6f}$")

    plt.xlabel(r"$r/r_s$")
    plt.ylabel(r"$f_\alpha(r)$")
    plt.title("Función métrica y horizontes reales")
    plt.grid(True, alpha=0.3)
    plt.ylim(-0.15, 1.1)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_metric_zoom_transition(horizons):
    """
    Zoom de f_alpha cerca de la transición/horizontes.
    """
    rs = r_s(M)
    La = L_alpha(M, k)
    R_dS = np.sqrt(3.0 / Lambda_eff(M, k, xi))

    r_values = np.linspace(0.85 * rs, 1.02 * rs, 10000)
    f_values = f_alpha(M, r_values, k, Delta, xi)

    plt.figure(figsize=(10, 6))
    plt.plot(r_values / rs, f_values, label=r"$f_\alpha(r)$")
    plt.axhline(0.0, color="black", linewidth=1.0)

    plt.axvline(La / rs, linestyle=":", label=r"$L_\alpha$")
    plt.axvline(R_dS / rs, linestyle="--", label=r"$R_{\rm dS}$ ideal")
    plt.axvline(1.0, linestyle="-.", label=r"$r_s$")

    for idx, h in enumerate(horizons, start=1):
        plt.axvline(h / rs, linestyle="--", label=rf"horizonte {idx}")

    plt.xlabel(r"$r/r_s$")
    plt.ylabel(r"$f_\alpha(r)$")
    plt.title("Zoom causal cerca de la transición")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_null_coordinate_speeds(horizons):
    """
    Dibuja dr/dt = ± c f(r) en unidades de c.

    En unidades normalizadas:

        (1/c) dr/dt = ± f(r)
    """
    rs = r_s(M)

    r_values = np.linspace(0.001 * rs, 2.0 * rs, 8000)
    f_values = f_alpha(M, r_values, k, Delta, xi)

    plt.figure(figsize=(10, 6))
    plt.plot(r_values / rs, f_values, label=r"saliente: $(1/c)dr/dt=+f$")
    plt.plot(r_values / rs, -f_values, "--", label=r"entrante: $(1/c)dr/dt=-f$")
    plt.axhline(0.0, color="black", linewidth=1.0)

    for idx, h in enumerate(horizons, start=1):
        plt.axvline(h / rs, linestyle=":", label=rf"horizonte {idx}")

    plt.xlabel(r"$r/r_s$")
    plt.ylabel(r"velocidad coordenada normalizada")
    plt.title("Rayos radiales nulos: velocidades coordenadas")
    plt.grid(True, alpha=0.3)
    plt.ylim(-1.1, 1.1)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_tortoise_coordinate(horizons):
    """
    Dibuja coordenada tortuga por segmentos.
    """
    rs = r_s(M)

    segments = compute_tortoise_segments(horizons, M, k, Delta, xi)

    plt.figure(figsize=(10, 6))

    for idx, (r_values, r_star, f_values) in enumerate(segments, start=1):
        plt.plot(r_values / rs, r_star / rs, label=f"segmento {idx}")

    for idx, h in enumerate(horizons, start=1):
        plt.axvline(h / rs, linestyle=":", label=rf"horizonte {idx}")

    plt.xlabel(r"$r/r_s$")
    plt.ylabel(r"$r_*/r_s$ por segmento")
    plt.title(r"Coordenada tortuga $r_*=\int dr/f(r)$")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_penrose_like_compactified(horizons):
    """
    Construye un diagrama cualitativo tipo Penrose 1+1 muy básico.

    No es un diagrama global exacto.
    Solo compactifica coordenadas nulas construidas desde r_*:

        u = ct - r_*
        v = ct + r_*

    y muestra familias de líneas u=cte, v=cte.

    Esto sirve como visualización preliminar de cómo los horizontes
    actúan como fronteras causales.
    """
    rs = r_s(M)

    segments = compute_tortoise_segments(horizons, M, k, Delta, xi)

    if not segments:
        return

    # Usamos el segmento exterior si existe; si no, el último.
    r_values, r_star, _ = segments[-1]

    # Normalizamos r_* para evitar números enormes.
    x = r_star / rs

    # Creamos tiempos normalizados.
    T_values = np.linspace(-8.0, 8.0, 12)

    plt.figure(figsize=(8, 8))

    # Compactificación sencilla:
    # U = arctan(u), V = arctan(v)
    # X = (V - U)/2, T = (V + U)/2

    for T0 in T_values:
        u = T0 - x
        v = T0 + x

        U = np.arctan(u)
        V = np.arctan(v)

        Xc = 0.5 * (V - U)
        Tc = 0.5 * (V + U)

        plt.plot(Xc, Tc, alpha=0.7)

    plt.xlabel("X compactificada")
    plt.ylabel("T compactificada")
    plt.title("Diagrama causal compactificado preliminar exterior")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

if __name__ == "__main__":
    horizons_found = print_report()

    plot_metric_function(horizons_found)
    plot_metric_zoom_transition(horizons_found)
    plot_null_coordinate_speeds(horizons_found)
    plot_tortoise_coordinate(horizons_found)
    plot_penrose_like_compactified(horizons_found)