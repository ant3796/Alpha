import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# COSMOGÉNESIS ALPHA
# PASO 11 - ACTIVADOR POR SUPERFICIE ATRAPADA
# ============================================================
#
# Objetivo:
#   Explorar una formulación más fundamental del activador alpha.
#
# Idea:
#   En vez de pensar que alpha se activa solo por un umbral de curvatura,
#   probamos un activador basado en compactidad causal:
#
#       C = 2Gm/(c^2 R)
#
#   En simetría esférica:
#
#       C < 1  -> superficie no atrapada
#       C = 1  -> superficie marginalmente atrapada / horizonte aparente
#       C > 1  -> superficie atrapada
#
# En el modelo alpha estático:
#
#       f_alpha(r) = 1 - r_s mu_alpha(r)/r
#
# Por tanto:
#
#       C_alpha(r) = r_s mu_alpha(r)/r
#
# y:
#
#       f_alpha = 1 - C_alpha
#
# Eso significa que los horizontes del modelo alpha aparecen cuando:
#
#       C_alpha = 1
#
# Este paso compara:
#
#   1. Compactidad Schwarzschild.
#   2. Compactidad efectiva alpha.
#   3. Activador antiguo por curvatura.
#   4. Activador nuevo por atrapamiento causal.
#   5. Toy model dinámico de colapso de una superficie.
#
# Importante:
#   Esto NO es todavía una simulación dinámica completa de relatividad
#   general. Es un laboratorio geométrico para construir el principio
#   de activación del modelo alpha.
# ============================================================


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

# Caso canónico de los pasos anteriores:
Delta = 1.0
xi = 1.0

# Valor crítico refinado obtenido en el Paso 8/Paso 10:
kcrit = 26.81910056848

# Usamos un caso cuasi-crítico supercrítico:
# Tiene doble horizonte, pero muy cerca de la frontera extremal.
epsilon_supercritico = 1e-4
k_alpha = kcrit * (1.0 + epsilon_supercritico)

# Activador por atrapamiento:
# Queremos que alpha empiece a encenderse antes de C=1.
C0 = 0.95
Delta_C = 0.05

# Malla radial adimensional:
# y = r/r_s
y_min = 1e-4
y_max = 3.0
n_points = 6000


# ============================================================
# FUNCIONES MATEMÁTICAS AUXILIARES
# ============================================================

def smoothstep_c2(s):
    """
    Smoothstep quíntico C2:

        S(s) = 6s^5 - 15s^4 + 10s^3

    Conecta 0 -> 1 con derivadas primera y segunda nulas
    en los extremos.
    """
    return 6.0 * s**5 - 15.0 * s**4 + 10.0 * s**3


def clipped_smoothstep(z):
    """
    Smoothstep recortado:

        z <= 0 -> 0
        z >= 1 -> 1
        0 < z < 1 -> smoothstep_c2(z)

    Sirve para construir activadores suaves.
    """
    z_arr = np.asarray(z, dtype=float)

    scalar_input = False
    if z_arr.ndim == 0:
        z_arr = z_arr.reshape(1)
        scalar_input = True

    out = np.zeros_like(z_arr)

    mask_mid = (z_arr > 0.0) & (z_arr < 1.0)
    mask_high = z_arr >= 1.0

    out[mask_high] = 1.0

    if np.any(mask_mid):
        out[mask_mid] = smoothstep_c2(z_arr[mask_mid])

    if scalar_input:
        return float(out[0])

    return out


# ============================================================
# MODELO ALPHA ADIMENSIONAL
# ============================================================

def alpha_L_over_rs(k):
    """
    Calcula L_alpha/r_s para la definición actual del modelo alpha.

    Del modelo:

        x(r) = K_Sch/K_alpha = (L_alpha/r)^6

    Evaluando en r_s:

        (L_alpha/r_s)^6 = 256*pi^2/(3k^2)

    Por tanto:

        L_alpha/r_s = [256*pi^2/(3k^2)]^(1/6)
    """
    return ((256.0 * np.pi**2) / (3.0 * k**2)) ** (1.0 / 6.0)


def chi_curvature_from_x(x, Delta):
    """
    Activador antiguo por curvatura:

        chi = 0 para x <= 1
        chi = smoothstep para 1 < x < 1+Delta
        chi = 1 para x >= 1+Delta

    donde:

        x = K_Sch/K_alpha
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


def x_curvature_alpha(y, k):
    """
    Cociente de curvatura del modelo alpha en unidades y=r/r_s:

        x(y) = (L_alpha/r)^6 = (Lbar/y)^6
    """
    Lbar = alpha_L_over_rs(k)
    y_arr = np.asarray(y, dtype=float)

    return (Lbar / y_arr) ** 6


def mu_alpha(y, k, Delta, xi):
    """
    Perfil de masa efectiva alpha:

        mu = 1 - chi(x)[1 - xi*x^(-1/2)]

    Exterior:
        chi = 0 -> mu = 1

    Interior profundo:
        chi = 1 -> mu = xi*x^(-1/2)
        como x=(L/r)^6, entonces mu ~ xi*(r/L)^3
    """
    y_arr = np.asarray(y, dtype=float)

    x = x_curvature_alpha(y_arr, k)
    chi = chi_curvature_from_x(x, Delta)

    return 1.0 - chi * (1.0 - xi * x**(-0.5))


def f_alpha(y, k, Delta, xi):
    """
    Función métrica alpha en unidades y=r/r_s:

        f_alpha(y) = 1 - mu_alpha(y)/y
    """
    y_arr = np.asarray(y, dtype=float)
    mu = mu_alpha(y_arr, k, Delta, xi)

    return 1.0 - mu / y_arr


def compactness_alpha(y, k, Delta, xi):
    """
    Compactidad efectiva alpha:

        C_alpha(y) = mu_alpha(y)/y

    Como:

        f_alpha = 1 - C_alpha

    la condición de horizonte es:

        C_alpha = 1
    """
    y_arr = np.asarray(y, dtype=float)
    mu = mu_alpha(y_arr, k, Delta, xi)

    return mu / y_arr


def compactness_schwarzschild(y):
    """
    Compactidad Schwarzschild pura:

        C_Sch(y) = 1/y

    porque y=r/r_s.
    """
    y_arr = np.asarray(y, dtype=float)

    return 1.0 / y_arr


def trap_activator_from_C(C, C0=0.95, Delta_C=0.05):
    """
    Activador por atrapamiento causal.

    Queremos:

        A_trap = 0 si C <= C0
        A_trap = 1 si C >= C0 + Delta_C

    Si elegimos:
        C0 = 0.95
        Delta_C = 0.05

    entonces:
        A_trap empieza a encenderse en C=0.95
        y está completamente activo en C=1.00

    Interpretación:
        el mecanismo alpha empieza antes de la formación completa
        de la superficie atrapada.
    """
    C_arr = np.asarray(C, dtype=float)

    z = (C_arr - C0) / Delta_C

    return clipped_smoothstep(z)


# ============================================================
# BÚSQUEDA DE HORIZONTES / SUPERFICIES ATRAPADAS
# ============================================================

def bisection_root(func, a, b, tol=1e-13, max_iter=300):
    """
    Raíz por bisección en [a,b].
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


def find_roots_on_grid(func, y_grid):
    """
    Busca raíces usando cambios de signo en una malla.
    """
    values = func(y_grid)
    roots = []

    for i in range(len(y_grid) - 1):
        f1 = values[i]
        f2 = values[i + 1]

        if not np.isfinite(f1) or not np.isfinite(f2):
            continue

        if abs(f1) < 1e-12:
            roots.append(y_grid[i])

        if f1 * f2 < 0.0:
            try:
                root = bisection_root(func, y_grid[i], y_grid[i + 1])
                roots.append(root)
            except Exception:
                pass

    roots = sorted(roots)

    clean_roots = []

    for root in roots:
        if not clean_roots:
            clean_roots.append(root)
        else:
            if abs(root - clean_roots[-1]) > 1e-7:
                clean_roots.append(root)

    return clean_roots


def classify_by_compactness(C):
    """
    Clasifica una superficie según compactidad.

        C < 1  -> no atrapada
        C = 1  -> marginal
        C > 1  -> atrapada
    """
    if C < 1.0:
        return "no_atrapada"

    if np.isclose(C, 1.0, atol=1e-10):
        return "marginal"

    return "atrapada"


# ============================================================
# TOY MODEL DINÁMICO DE COLAPSO
# ============================================================

def collapse_radius_profile(tau, R0=5.0, R_final=0.4, tau_c=0.0, width=1.0):
    """
    Perfil de colapso de juguete para una superficie exterior.

    R(tau) pasa suavemente de R0 a R_final.

    Parámetros:
        tau: tiempo adimensional
        R0: radio inicial en unidades r_s
        R_final: radio final en unidades r_s
        tau_c: tiempo central de la transición
        width: anchura temporal de la transición

    Devuelve:
        R(tau)/r_s
    """
    tau_arr = np.asarray(tau, dtype=float)

    # Sigmoide descendente:
    s = 1.0 / (1.0 + np.exp(-(tau_arr - tau_c) / width))

    return R0 * (1.0 - s) + R_final * s


def toy_collapse_compactness(R_over_rs):
    """
    Compactidad de una superficie de masa total fija.

    Si R está en unidades r_s:

        C = r_s/R = 1/R_over_rs
    """
    return 1.0 / R_over_rs


# ============================================================
# REPORTES
# ============================================================

def print_static_report():
    """
    Reporte principal del activador estático alpha.
    """
    Lbar = alpha_L_over_rs(k_alpha)

    y_grid = np.unique(
        np.sort(
            np.concatenate(
                [
                    np.logspace(np.log10(y_min), np.log10(y_max), n_points),
                    np.linspace(0.4, 1.4, n_points),
                ]
            )
        )
    )

    C_sch = compactness_schwarzschild(y_grid)
    C_a = compactness_alpha(y_grid, k_alpha, Delta, xi)
    f_a = f_alpha(y_grid, k_alpha, Delta, xi)
    x_a = x_curvature_alpha(y_grid, k_alpha)
    A_K = chi_curvature_from_x(x_a, Delta)
    A_C = trap_activator_from_C(C_a, C0, Delta_C)

    horizons = find_roots_on_grid(
        lambda y: f_alpha(y, k_alpha, Delta, xi),
        y_grid
    )

    trap_boundaries = find_roots_on_grid(
        lambda y: compactness_alpha(y, k_alpha, Delta, xi) - 1.0,
        y_grid
    )

    old_activation_start = find_roots_on_grid(
        lambda y: x_curvature_alpha(y, k_alpha) - 1.0,
        y_grid
    )

    old_activation_full = find_roots_on_grid(
        lambda y: x_curvature_alpha(y, k_alpha) - (1.0 + Delta),
        y_grid
    )

    new_activation_start = find_roots_on_grid(
        lambda y: compactness_alpha(y, k_alpha, Delta, xi) - C0,
        y_grid
    )

    print("\n============================================================")
    print("COSMOGÉNESIS ALPHA - PASO 11")
    print("ACTIVADOR POR SUPERFICIE ATRAPADA")
    print("============================================================")
    print(f"Delta                         = {Delta:.6e}")
    print(f"xi                            = {xi:.6e}")
    print(f"kcrit                         = {kcrit:.12e}")
    print(f"epsilon supercrítico           = {epsilon_supercritico:.6e}")
    print(f"k_alpha                        = {k_alpha:.12e}")
    print(f"L_alpha/r_s                    = {Lbar:.12e}")
    print("------------------------------------------------------------")
    print("Activador por atrapamiento propuesto:")
    print(f"C0                             = {C0:.6e}")
    print(f"Delta_C                        = {Delta_C:.6e}")
    print(f"activación completa en C        = {C0 + Delta_C:.6e}")
    print("------------------------------------------------------------")

    print("HORIZONTES / SUPERFICIES MARGINALMENTE ATRAPADAS")
    print("Condición equivalente: f_alpha=0 <=> C_alpha=1")
    print("------------------------------------------------------------")

    if horizons:
        for i, h in enumerate(horizons, start=1):
            label = "r_-" if i == 1 and len(horizons) > 1 else "r_+"
            print(
                f"{label:4s} | y=r/r_s={h:.12e} | "
                f"C_alpha={compactness_alpha(h, k_alpha, Delta, xi):.12e} | "
                f"f_alpha={f_alpha(h, k_alpha, Delta, xi):+.3e}"
            )
    else:
        print("No se detectan horizontes por cambio de signo.")

    print("------------------------------------------------------------")
    print("Comprobación compactidad C_alpha=1:")
    if trap_boundaries:
        for root in trap_boundaries:
            print(f"C_alpha=1 en y={root:.12e}")
    else:
        print("No se detectan cruces C_alpha=1.")

    print("------------------------------------------------------------")
    print("ACTIVADOR ANTIGUO POR CURVATURA")
    print("x=K/K_alpha")
    print("------------------------------------------------------------")
    if old_activation_start:
        for root in old_activation_start:
            print(f"x=1 inicio transición antigua en y={root:.12e}")

    if old_activation_full:
        for root in old_activation_full:
            print(f"x=1+Delta activación antigua completa en y={root:.12e}")

    print("------------------------------------------------------------")
    print("ACTIVADOR NUEVO POR COMPACTIDAD")
    print("A_trap empieza cuando C_alpha=C0")
    print("------------------------------------------------------------")
    if new_activation_start:
        for root in new_activation_start:
            print(f"C_alpha=C0 en y={root:.12e}")

    print("------------------------------------------------------------")
    print("LECTURA:")
    print("Si A_trap se enciende cerca de C=1, alpha puede interpretarse")
    print("como respuesta efectiva a la formación de superficie atrapada.")
    print("============================================================\n")


def print_toy_collapse_report():
    """
    Reporte de juguete para colapso dinámico de una superficie.
    """
    tau = np.linspace(-8.0, 8.0, 4000)
    R = collapse_radius_profile(
        tau,
        R0=5.0,
        R_final=0.4,
        tau_c=0.0,
        width=1.0
    )

    C = toy_collapse_compactness(R)
    A = trap_activator_from_C(C, C0, Delta_C)

    # Buscamos tiempos de cruce C=C0 y C=1.
    tau_C0 = np.nan
    tau_C1 = np.nan

    idx_C0 = np.where(np.diff(np.sign(C - C0)) != 0)[0]
    idx_C1 = np.where(np.diff(np.sign(C - 1.0)) != 0)[0]

    if len(idx_C0) > 0:
        i = idx_C0[0]
        tau_C0 = tau[i]

    if len(idx_C1) > 0:
        i = idx_C1[0]
        tau_C1 = tau[i]

    print("\n============================================================")
    print("TOY MODEL DINÁMICO DE COLAPSO")
    print("============================================================")
    print("Radio exterior de juguete: R(tau)/r_s")
    print("Compactidad: C(tau)=1/[R(tau)/r_s]")
    print("------------------------------------------------------------")
    print(f"R inicial/r_s                 = {R[0]:.6e}")
    print(f"R final/r_s                   = {R[-1]:.6e}")
    print(f"C inicial                     = {C[0]:.6e}")
    print(f"C final                       = {C[-1]:.6e}")
    print("------------------------------------------------------------")
    print(f"tau cuando C=C0≈{C0:.3f}      = {tau_C0:.6e}")
    print(f"tau cuando C=1                = {tau_C1:.6e}")
    print("------------------------------------------------------------")
    print("Interpretación:")
    print("A_trap se enciende antes del horizonte aparente si C0<1.")
    print("Esto modela una respuesta geométrica previa al atrapamiento total.")
    print("============================================================\n")


# ============================================================
# GRÁFICAS
# ============================================================

def plot_static_compactness():
    """
    Grafica compactidad Schwarzschild y alpha.
    """
    y_grid = np.unique(
        np.sort(
            np.concatenate(
                [
                    np.logspace(np.log10(y_min), np.log10(y_max), n_points),
                    np.linspace(0.4, 1.4, n_points),
                ]
            )
        )
    )

    C_sch = compactness_schwarzschild(y_grid)
    C_a = compactness_alpha(y_grid, k_alpha, Delta, xi)

    plt.figure(figsize=(10, 6))
    plt.plot(y_grid, C_sch, label=r"$\mathcal{C}_{\rm Sch}=1/y$")
    plt.plot(y_grid, C_a, label=r"$\mathcal{C}_\alpha=\mu_\alpha/y$")
    plt.axhline(1.0, linestyle="--", label=r"$\mathcal{C}=1$")
    plt.axhline(C0, linestyle=":", label=rf"$\mathcal{{C}}_0={C0}$")
    plt.xlabel(r"$y=r/r_s$")
    plt.ylabel(r"compactidad $\mathcal{C}$")
    plt.title("Compactidad: Schwarzschild vs modelo α")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.ylim(-0.1, 2.5)
    plt.tight_layout()
    plt.show()


def plot_static_f_and_trapped_region():
    """
    Grafica f_alpha y marca región atrapada.
    """
    y_grid = np.linspace(0.7, 1.1, 8000)
    f_a = f_alpha(y_grid, k_alpha, Delta, xi)
    C_a = compactness_alpha(y_grid, k_alpha, Delta, xi)

    trapped_mask = C_a > 1.0

    plt.figure(figsize=(10, 6))
    plt.plot(y_grid, f_a, label=r"$f_\alpha=1-\mathcal{C}_\alpha$")
    plt.axhline(0.0, linestyle="--", label=r"$f=0$")
    plt.fill_between(
        y_grid,
        np.min(f_a),
        np.max(f_a),
        where=trapped_mask,
        alpha=0.2,
        label="región atrapada"
    )
    plt.xlabel(r"$y=r/r_s$")
    plt.ylabel(r"$f_\alpha(y)$")
    plt.title("Horizontes y región atrapada en el modelo α")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_activators_comparison():
    """
    Compara activador por curvatura y activador por compactidad.
    """
    y_grid = np.linspace(0.7, 1.2, 8000)

    x_a = x_curvature_alpha(y_grid, k_alpha)
    C_a = compactness_alpha(y_grid, k_alpha, Delta, xi)

    A_K = chi_curvature_from_x(x_a, Delta)
    A_C = trap_activator_from_C(C_a, C0, Delta_C)

    plt.figure(figsize=(10, 6))
    plt.plot(y_grid, A_K, label=r"activador antiguo $A_K=\chi(K/K_\alpha)$")
    plt.plot(y_grid, A_C, label=r"activador atrapamiento $A_{\rm trap}=\chi(\mathcal{C})$")
    plt.axvline(1.0, linestyle="--", label=r"$r_s$")
    plt.xlabel(r"$y=r/r_s$")
    plt.ylabel("activación")
    plt.title("Comparación de activadores: curvatura vs atrapamiento causal")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_toy_collapse():
    """
    Grafica el toy model dinámico de colapso.
    """
    tau = np.linspace(-8.0, 8.0, 4000)

    R = collapse_radius_profile(
        tau,
        R0=5.0,
        R_final=0.4,
        tau_c=0.0,
        width=1.0
    )

    C = toy_collapse_compactness(R)
    A = trap_activator_from_C(C, C0, Delta_C)

    plt.figure(figsize=(10, 6))
    plt.plot(tau, R, label=r"$R(\tau)/r_s$")
    plt.plot(tau, C, label=r"$\mathcal{C}(\tau)$")
    plt.plot(tau, A, label=r"$A_{\rm trap}(\tau)$")
    plt.axhline(1.0, linestyle="--", label=r"$\mathcal{C}=1$")
    plt.axhline(C0, linestyle=":", label=rf"$\mathcal{{C}}_0={C0}$")
    plt.xlabel(r"tiempo adimensional $\tau$")
    plt.ylabel("valor")
    plt.title("Toy model: activación alpha durante colapso")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_theta_cartoon():
    """
    Dibuja una representación conceptual de expansiones nulas.

    No calcula theta+ y theta- dinámicas reales.
    Sirve para visualizar:
        fuera: theta+ > 0, theta- < 0
        marginal: theta+ = 0
        atrapada: theta+ < 0, theta- < 0
    """
    y = np.linspace(0.5, 1.5, 1000)

    # Cartoon:
    # theta_plus proporcional a 1-C para Schwarzschild.
    C = 1.0 / y
    theta_plus = 1.0 - C
    theta_minus = -1.0 - 0.0 * y

    plt.figure(figsize=(10, 6))
    plt.plot(y, theta_plus, label=r"cartoon $\theta_+$ saliente")
    plt.plot(y, theta_minus, label=r"cartoon $\theta_-$ entrante")
    plt.axhline(0.0, linestyle="--")
    plt.axvline(1.0, linestyle=":", label=r"$\mathcal{C}=1$")
    plt.fill_between(
        y,
        -1.5,
        1.0,
        where=(C > 1.0),
        alpha=0.2,
        label="región atrapada"
    )
    plt.xlabel(r"$y=r/r_s$")
    plt.ylabel("signo de expansión")
    plt.title("Idea de superficie atrapada: ambas expansiones negativas")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

if __name__ == "__main__":

    print_static_report()
    print_toy_collapse_report()

    plot_static_compactness()
    plot_static_f_and_trapped_region()
    plot_activators_comparison()
    plot_toy_collapse()
    plot_theta_cartoon()

    print("\n============================================================")
    print("LECTURA FINAL DEL PASO 11")
    print("============================================================")
    print("1. Una superficie atrapada aparece cuando C>1.")
    print("2. Una superficie marginalmente atrapada cumple C=1.")
    print("3. En el modelo alpha estático, f_alpha=1-C_alpha.")
    print("4. Por tanto, los horizontes alpha equivalen a C_alpha=1.")
    print("5. El activador por compactidad A_trap permite reinterpretar alpha")
    print("   como una respuesta geométrica previa al atrapamiento causal.")
    print("6. Este paso no sustituye al activador por curvatura todavía;")
    print("   propone una formulación más fundamental basada en colapso geométrico.")
    print("============================================================\n")