import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# COSMOGÉNESIS ALPHA
# PASO 1 - ¿EL NÚCLEO ALPHA ADMITE LECTURA COMO PARCHE DE SITTER?
# ============================================================
#
# Objetivo:
#   Verificar si el núcleo regular del modelo alpha maduro puede
#   aproximarse de forma controlada por un parche de de Sitter.
#
# Qué comprobamos:
#
#   1. Calculamos f_alpha(r) del modelo maduro.
#   2. Calculamos f_dS(r) = 1 - Lambda_eff r^2 / 3.
#   3. Medimos el error absoluto y relativo entre ambos.
#   4. Calculamos el horizonte estático de de Sitter:
#
#          R_dS = sqrt(3 / Lambda_eff) = c / H_alpha
#
#   5. Comparamos R_dS con r_s y L_alpha.
#   6. Dibujamos radios físicos R(tau)=a(tau) chi dentro del parche cosmológico.
#
# Interpretación:
#   Si f_alpha ~ f_dS en el núcleo, entonces el núcleo alpha puede
#   interpretarse localmente como una región de de Sitter.
#
# Importante:
#   Esto NO demuestra que el interior sea un universo completo.
#   Solo comprueba si el núcleo admite una descripción local compatible
#   con un parche cosmológico de de Sitter.
# ============================================================


# ============================================================
# CONSTANTES FÍSICAS
# ============================================================

G = 6.67430e-11              # Constante gravitacional [m^3 kg^-1 s^-2]
c = 299792458.0              # Velocidad de la luz [m/s]
M_sun = 1.98847e30           # Masa solar [kg]

# Constante cosmológica observada de referencia.
# Solo se usa para comparar escalas.
LAMBDA_OBS = 1.1056e-52      # [m^-2]


# ============================================================
# PARÁMETROS DEL MODELO
# ============================================================

# Caso base: agujero negro de 10 masas solares
M = 10.0 * M_sun

# Parámetro crítico de densidad
k = 30.0

# Anchura de transición en x = K/K_alpha
Delta = 1.0

# Intensidad del núcleo regular
xi = 1.0


# ============================================================
# FUNCIONES BÁSICAS DEL MODELO ALPHA
# ============================================================

def r_s(M: float) -> float:
    """
    Calcula el radio de Schwarzschild.

    Parámetros:
        M: masa [kg]

    Devuelve:
        r_s [m]
    """
    return 2.0 * G * M / c**2


def rho_mean(M: float, r: float) -> float:
    """
    Calcula la densidad media dentro de una esfera de radio r.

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
    Calcula el umbral crítico de curvatura alpha:

        K_alpha = (G^2 / c^4) rho_alpha^2
        rho_alpha = k rho(r_s)

    Parámetros:
        M: masa [kg]
        k: factor adimensional

    Devuelve:
        K_alpha [m^-4]
    """
    rs = r_s(M)
    rho_h = rho_mean(M, rs)
    rho_a = k * rho_h

    return (G**2 / c**4) * rho_a**2


def L_alpha(M: float, k: float) -> float:
    """
    Calcula la escala crítica L_alpha definida por:

        x(r) = K_sch / K_alpha = (L_alpha / r)^6

    Parámetros:
        M: masa [kg]
        k: factor crítico

    Devuelve:
        L_alpha [m]
    """
    Ka = K_alpha(M, k)

    return (48.0 * G**2 * M**2 / (c**4 * Ka)) ** (1.0 / 6.0)


def Lambda_eff(M: float, k: float, xi: float = 1.0) -> float:
    """
    Calcula la constante cosmológica efectiva del núcleo alpha.

    En el centro:

        M_eff(r) ~ M xi (r / L_alpha)^3

    Entonces:

        f_alpha(r) ~ 1 - [2GM xi / (c^2 L_alpha^3)] r^2

    Comparando con de Sitter:

        f_dS(r) = 1 - Lambda_eff r^2 / 3

    Obtenemos:

        Lambda_eff = 6GM xi / (c^2 L_alpha^3)

    Parámetros:
        M: masa [kg]
        k: factor crítico
        xi: intensidad del núcleo

    Devuelve:
        Lambda_eff [m^-2]
    """
    La = L_alpha(M, k)

    return 6.0 * G * M * xi / (c**2 * La**3)


def H_alpha(M: float, k: float, xi: float = 1.0) -> float:
    """
    Calcula el parámetro de Hubble efectivo asociado a Lambda_eff.

    Para de Sitter:

        H^2 = Lambda c^2 / 3

    Parámetros:
        M: masa [kg]
        k: factor crítico
        xi: intensidad del núcleo

    Devuelve:
        H_alpha [s^-1]
    """
    Lam = Lambda_eff(M, k, xi)

    return c * np.sqrt(Lam / 3.0)


# ============================================================
# MODELO MADURO: TRANSICIÓN Y MASA EFECTIVA
# ============================================================

def smoothstep_c2(s):
    """
    Smoothstep quíntica C2:

        chi(s) = 6s^5 - 15s^4 + 10s^3

    Esta función conecta 0 -> 1 manteniendo continuidad hasta segunda derivada.
    """
    return 6.0 * s**5 - 15.0 * s**4 + 10.0 * s**3


def chi_delta_from_x(x, Delta):
    """
    Función de transición por tramos:

        chi = 0                         si x <= 1
        chi = smoothstep_c2((x-1)/Delta) si 1 < x < 1 + Delta
        chi = 1                         si x >= 1 + Delta

    Parámetros:
        x: valor o array de K/K_alpha
        Delta: anchura de transición

    Devuelve:
        chi(x)
    """
    x = np.asarray(x, dtype=float)
    chi = np.zeros_like(x)

    mask_mid = (x > 1.0) & (x < 1.0 + Delta)
    mask_high = x >= 1.0 + Delta

    chi[mask_high] = 1.0

    if np.any(mask_mid):
        s = (x[mask_mid] - 1.0) / Delta
        chi[mask_mid] = smoothstep_c2(s)

    return chi


def x_ratio(M: float, r, k: float):
    """
    Calcula:

        x(r) = K_sch / K_alpha = (L_alpha / r)^6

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
    Perfil de masa efectiva regularizada:

        mu_alpha(x) = 1 - chi_delta(x) [1 - xi x^(-1/2)]

    Propiedades:
        - Exterior:
              x <= 1 -> chi = 0 -> mu = 1

        - Interior profundo:
              chi = 1 -> mu = xi x^(-1/2)

          Como x = (L/r)^6:

              x^(-1/2) = (r/L)^3

          Por tanto:

              mu ~ r^3

    Parámetros:
        M: masa [kg]
        r: radio o array [m]
        k: factor crítico
        Delta: anchura de transición
        xi: intensidad del núcleo

    Devuelve:
        mu_alpha(r)
    """
    x = x_ratio(M, r, k)
    chi = chi_delta_from_x(x, Delta)

    return 1.0 - chi * (1.0 - xi * x**(-0.5))


def f_alpha(M: float, r, k: float, Delta: float, xi: float):
    """
    Función métrica madura:

        f_alpha(r) = 1 - r_s mu_alpha(r) / r

    Parámetros:
        M: masa [kg]
        r: radio o array [m]
        k: factor crítico
        Delta: anchura de transición
        xi: intensidad del núcleo

    Devuelve:
        f_alpha(r)
    """
    rs = r_s(M)
    mu = mu_alpha(M, r, k, Delta, xi)

    return 1.0 - (rs * mu / r)


def f_de_sitter(M: float, r, k: float, xi: float):
    """
    Aproximación estática de de Sitter:

        f_dS(r) = 1 - Lambda_eff r^2 / 3

    Parámetros:
        M: masa [kg]
        r: radio o array [m]
        k: factor crítico
        xi: intensidad del núcleo

    Devuelve:
        f_dS(r)
    """
    Lam = Lambda_eff(M, k, xi)

    return 1.0 - (Lam * r**2 / 3.0)


# ============================================================
# FUNCIONES COSMOLÓGICAS DE SITTER
# ============================================================

def scale_factor_de_sitter(tau, H: float, a0: float = 1.0):
    """
    Factor de escala de de Sitter:

        a(tau) = a0 exp(H tau)

    Parámetros:
        tau: tiempo cosmológico [s]
        H: parámetro de Hubble [s^-1]
        a0: factor inicial

    Devuelve:
        a(tau)
    """
    return a0 * np.exp(H * tau)


def physical_radius_from_comoving(tau, chi, H: float):
    """
    Radio físico en coordenadas cosmológicas planas de de Sitter:

        R(tau) = a(tau) chi
               = exp(H tau) chi

    Parámetros:
        tau: tiempo cosmológico [s]
        chi: radio comóvil [m]
        H: parámetro de Hubble [s^-1]

    Devuelve:
        R(tau) [m]
    """
    a = scale_factor_de_sitter(tau, H)

    return a * chi


def static_time_from_cosmic_time(tau, R, H: float):
    """
    Transformación formal entre coordenadas cosmológicas planas
    y coordenadas estáticas de de Sitter.

    En unidades SI, usando:

        f(R) = 1 - (H R / c)^2

    una relación habitual entre el tiempo estático T y el tiempo
    cosmológico tau es:

        T = tau - (1 / (2H)) ln[1 - (H R / c)^2]

    Esta expresión solo tiene sentido dentro del parche estático:

        H R / c < 1

    Parámetros:
        tau: tiempo cosmológico [s]
        R: radio físico [m]
        H: parámetro de Hubble [s^-1]

    Devuelve:
        T [s]

    Nota:
        Si H R / c >= 1, la expresión deja de ser real porque se
        ha cruzado el horizonte estático de de Sitter.
    """
    x = H * R / c

    # Evitamos logaritmos inválidos fuera del parche.
    safe = x < 1.0

    T = np.full_like(np.asarray(R, dtype=float), np.nan, dtype=float)

    if np.isscalar(tau):
        tau_array = tau
    else:
        tau_array = np.asarray(tau, dtype=float)

    T[safe] = tau_array[safe] - (1.0 / (2.0 * H)) * np.log(1.0 - x[safe]**2)

    return T


# ============================================================
# ANÁLISIS NUMÉRICO
# ============================================================

def print_report():
    """
    Imprime el reporte del paso 1.
    """
    rs = r_s(M)
    La = L_alpha(M, k)
    Lam = Lambda_eff(M, k, xi)
    H = H_alpha(M, k, xi)

    R_dS = np.sqrt(3.0 / Lam)

    print("\n============================================================")
    print("COSMOGÉNESIS ALPHA - PASO 1")
    print("¿EL NÚCLEO ALPHA ES LOCALMENTE UN PARCHE DE SITTER?")
    print("============================================================")
    print(f"M                         = {M:.6e} kg")
    print(f"M / M_sun                 = {M / M_sun:.6e}")
    print(f"k                         = {k:.6e}")
    print(f"Delta                     = {Delta:.6e}")
    print(f"xi                        = {xi:.6e}")
    print("------------------------------------------------------------")
    print(f"r_s                       = {rs:.6e} m")
    print(f"L_alpha                   = {La:.6e} m")
    print(f"L_alpha / r_s             = {La / rs:.6e}")
    print("------------------------------------------------------------")
    print(f"Lambda_eff                = {Lam:.6e} m^-2")
    print(f"Lambda_obs referencia     = {LAMBDA_OBS:.6e} m^-2")
    print(f"Lambda_eff / Lambda_obs   = {Lam / LAMBDA_OBS:.6e}")
    print("------------------------------------------------------------")
    print(f"H_alpha                   = {H:.6e} s^-1")
    print(f"1/H_alpha                 = {1.0 / H:.6e} s")
    print(f"R_dS = sqrt(3/Lambda_eff) = {R_dS:.6e} m")
    print(f"R_dS / r_s                = {R_dS / rs:.6e}")
    print(f"R_dS / L_alpha            = {R_dS / La:.6e}")
    print("------------------------------------------------------------")

    # Comprobación de error en distintas regiones internas.
    test_regions = [
        ("núcleo muy profundo", 1e-4, 1e-2),
        ("núcleo profundo", 1e-3, 5e-2),
        ("núcleo hasta 0.1 r_s", 1e-4, 1e-1),
        ("interior hasta 0.3 r_s", 1e-4, 3e-1),
        ("interior hasta 0.5 r_s", 1e-4, 5e-1),
    ]

    print("ERROR ENTRE f_alpha Y f_deSitter")
    print("------------------------------------------------------------")

    for label, rmin_factor, rmax_factor in test_regions:
        r_values = np.logspace(
            np.log10(rmin_factor),
            np.log10(rmax_factor),
            2000
        ) * rs

        fa = f_alpha(M, r_values, k, Delta, xi)
        fds = f_de_sitter(M, r_values, k, xi)

        abs_error = np.abs(fa - fds)

        # Error relativo protegido para evitar dividir por números demasiado pequeños.
        rel_error = abs_error / np.maximum(np.abs(fds), 1e-30)

        print(f"{label:24s} | r/r_s=[{rmin_factor:.1e}, {rmax_factor:.1e}] "
              f"| max abs = {np.max(abs_error):.6e} "
              f"| max rel = {np.max(rel_error):.6e}")

    print("============================================================\n")


# ============================================================
# GRÁFICAS
# ============================================================

def plot_static_patch_comparison():
    """
    Compara f_alpha(r) con f_dS(r) en el núcleo.
    """
    rs = r_s(M)

    # Región interna donde esperamos comportamiento de Sitter.
    r_values = np.logspace(-4, np.log10(0.6), 2500) * rs

    fa = f_alpha(M, r_values, k, Delta, xi)
    fds = f_de_sitter(M, r_values, k, xi)

    plt.figure(figsize=(10, 6))
    plt.plot(r_values / rs, fa, label=r"$f_\alpha(r)$")
    plt.plot(r_values / rs, fds, "--", label=r"$f_{\rm dS}(r)$")
    plt.xscale("log")
    plt.xlabel(r"$r/r_s$")
    plt.ylabel(r"$f(r)$")
    plt.title("Paso 1: núcleo α frente a parche estático de de Sitter")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_error_alpha_vs_desitter():
    """
    Dibuja el error absoluto y relativo entre f_alpha y f_dS.
    """
    rs = r_s(M)

    r_values = np.logspace(-4, np.log10(0.8), 3000) * rs

    fa = f_alpha(M, r_values, k, Delta, xi)
    fds = f_de_sitter(M, r_values, k, xi)

    abs_error = np.abs(fa - fds)
    rel_error = abs_error / np.maximum(np.abs(fds), 1e-30)

    plt.figure(figsize=(10, 6))
    plt.loglog(r_values / rs, abs_error)
    plt.xlabel(r"$r/r_s$")
    plt.ylabel(r"$|f_\alpha - f_{\rm dS}|$")
    plt.title("Error absoluto respecto a de Sitter")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.loglog(r_values / rs, rel_error)
    plt.xlabel(r"$r/r_s$")
    plt.ylabel(r"$|f_\alpha - f_{\rm dS}|/|f_{\rm dS}|$")
    plt.title("Error relativo respecto a de Sitter")
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_desitter_horizon_scales():
    """
    Compara las escalas r_s, L_alpha y R_dS.
    """
    rs = r_s(M)
    La = L_alpha(M, k)
    Lam = Lambda_eff(M, k, xi)
    R_dS = np.sqrt(3.0 / Lam)

    labels = [r"$r_s$", r"$L_\alpha$", r"$R_{\rm dS}$"]
    values = [rs, La, R_dS]

    plt.figure(figsize=(10, 6))
    plt.bar(labels, values)
    plt.ylabel("Escala [m]")
    plt.title("Escalas características del núcleo α")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

    labels_norm = [r"$r_s/r_s$", r"$L_\alpha/r_s$", r"$R_{\rm dS}/r_s$"]
    values_norm = [1.0, La / rs, R_dS / rs]

    plt.figure(figsize=(10, 6))
    plt.bar(labels_norm, values_norm)
    plt.ylabel(r"Escala normalizada por $r_s$")
    plt.title("Escalas características normalizadas")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_cosmological_patch_worldlines():
    """
    Dibuja radios físicos R(tau)=a(tau) chi para varios radios comóviles.

    Esto muestra cómo se comportaría una familia de observadores comóviles
    si el núcleo de Sitter se interpreta localmente en coordenadas cosmológicas.
    """
    rs = r_s(M)
    H = H_alpha(M, k, xi)

    R_dS = c / H

    # Usamos tiempo adimensional tau_bar = H tau.
    tau_bar = np.linspace(0.0, 4.0, 1000)

    # Tiempo físico asociado.
    tau = tau_bar / H

    # Radios comóviles elegidos como fracciones del horizonte de de Sitter.
    # Elegimos valores pequeños para que al principio estén dentro del parche.
    chi_values = [
        0.001 * R_dS,
        0.005 * R_dS,
        0.010 * R_dS,
        0.020 * R_dS,
        0.050 * R_dS,
    ]

    plt.figure(figsize=(10, 6))

    for chi in chi_values:
        R = physical_radius_from_comoving(tau, chi, H)
        plt.plot(tau_bar, R / rs, label=rf"$\chi/R_{{dS}}={chi/R_dS:.3f}$")

    plt.axhline(R_dS / rs, linestyle="--", label=r"$R_{\rm dS}$")
    plt.xlabel(r"$H_\alpha \tau$")
    plt.ylabel(r"$R(\tau)/r_s$")
    plt.title("Radios físicos comóviles dentro del parche de de Sitter")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_static_patch_validity():
    """
    Muestra cuándo las trayectorias comóviles cruzan el horizonte estático de de Sitter.

    La cantidad clave es:

        x = H R / c = R / R_dS

    El parche estático solo cubre:

        x < 1
    """
    H = H_alpha(M, k, xi)
    R_dS = c / H

    tau_bar = np.linspace(0.0, 6.0, 1200)
    tau = tau_bar / H

    chi_values = [
        0.001 * R_dS,
        0.005 * R_dS,
        0.010 * R_dS,
        0.020 * R_dS,
        0.050 * R_dS,
        0.100 * R_dS,
    ]

    plt.figure(figsize=(10, 6))

    for chi in chi_values:
        R = physical_radius_from_comoving(tau, chi, H)
        x = R / R_dS

        plt.plot(tau_bar, x, label=rf"$\chi/R_{{dS}}={chi/R_dS:.3f}$")

    plt.axhline(1.0, linestyle="--", label="límite parche estático")
    plt.xlabel(r"$H_\alpha \tau$")
    plt.ylabel(r"$R(\tau)/R_{\rm dS}$")
    plt.title("Validez del parche estático de de Sitter")
    plt.ylim(0.0, 2.0)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def print_coordinate_examples():
    """
    Imprime algunos ejemplos de transformación entre el tiempo cosmológico
    tau y el tiempo estático T dentro del parche de de Sitter.

    Esto no es aún un matching global.
    Solo muestra que, dentro de R<R_dS, la transformación es regular.
    """
    H = H_alpha(M, k, xi)
    R_dS = c / H

    print("============================================================")
    print("EJEMPLOS DE COORDENADAS EN EL PARCHE DE SITTER")
    print("============================================================")
    print("Usamos:")
    print("    R(tau) = exp(H tau) chi")
    print("    T = tau - (1/(2H)) ln[1 - (R/R_dS)^2]")
    print("------------------------------------------------------------")
    print(f"R_dS = {R_dS:.6e} m")
    print(f"H    = {H:.6e} s^-1")
    print("------------------------------------------------------------")

    examples = [
        (0.0, 0.01),
        (1.0, 0.01),
        (2.0, 0.01),
        (3.0, 0.01),
        (0.0, 0.05),
        (1.0, 0.05),
        (2.0, 0.05),
    ]

    for tau_bar, chi_fraction in examples:
        tau = tau_bar / H
        chi = chi_fraction * R_dS
        R = physical_radius_from_comoving(tau, chi, H)

        if R < R_dS:
            T = tau - (1.0 / (2.0 * H)) * np.log(1.0 - (R / R_dS)**2)

            print(
                f"H*tau={tau_bar:5.2f} | "
                f"chi/R_dS={chi_fraction:7.4f} | "
                f"R/R_dS={R/R_dS:9.6f} | "
                f"tau={tau:.6e} s | "
                f"T={T:.6e} s"
            )
        else:
            print(
                f"H*tau={tau_bar:5.2f} | "
                f"chi/R_dS={chi_fraction:7.4f} | "
                f"R/R_dS={R/R_dS:9.6f} | "
                f"FUERA DEL PARCHE ESTÁTICO"
            )

    print("============================================================\n")


# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

if __name__ == "__main__":
    print_report()
    print_coordinate_examples()

    plot_static_patch_comparison()
    plot_error_alpha_vs_desitter()
    plot_desitter_horizon_scales()
    plot_cosmological_patch_worldlines()
    plot_static_patch_validity()