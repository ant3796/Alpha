import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# COSMOGÉNESIS ALPHA - LABORATORIO DE JUGUETE
# ============================================================
#
# Objetivo:
#   Explorar si el núcleo tipo de Sitter del modelo alpha maduro
#   puede reinterpretarse como una región cosmológica expansiva.
#
# Qué hace este script:
#   1. Calcula el radio de Schwarzschild.
#   2. Calcula K_alpha a partir de densidad crítica.
#   3. Calcula L_alpha.
#   4. Calcula Lambda_eff del núcleo de Sitter.
#   5. Calcula H_alpha asociado.
#   6. Simula a(t) = exp(H_alpha t).
#   7. Barre masas para ver cómo escala Lambda_eff.
#   8. Estima qué masa daría una Lambda_eff parecida a Lambda cosmológica.
#
# Importante:
#   Esto NO demuestra que el universo venga de un agujero negro.
#   Esto es un laboratorio numérico para explorar la idea.
# ============================================================


# ============================================================
# CONSTANTES FÍSICAS
# ============================================================

G = 6.67430e-11             # constante gravitacional [m^3 kg^-1 s^-2]
c = 299792458.0             # velocidad de la luz [m/s]
M_sun = 1.98847e30          # masa solar [kg]

# Valor aproximado de la constante cosmológica observada.
# No la usamos como "verdad absoluta", solo como referencia numérica.
LAMBDA_OBS = 1.1056e-52     # [m^-2]


# ============================================================
# PARÁMETROS DEL MODELO ALPHA
# ============================================================

# Masa de prueba inicial: agujero negro de 10 masas solares
M = 10.0 * M_sun

# Parámetro de densidad crítica
k = 30.0

# Anchura de transición en x = K/K_alpha
Delta = 1.0

# Intensidad del núcleo regular
xi = 1.0


# ============================================================
# FUNCIONES BASE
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

    rho = 3M / (4 pi r^3)

    Parámetros:
        M: masa [kg]
        r: radio [m]

    Devuelve:
        densidad de masa [kg/m^3]
    """
    return 3.0 * M / (4.0 * np.pi * r**3)


def K_sch(M: float, r: float) -> float:
    """
    Escalar de Kretschmann de Schwarzschild.

    K = 48 G^2 M^2 / (c^4 r^6)

    Parámetros:
        M: masa [kg]
        r: radio [m]

    Devuelve:
        K [m^-4]
    """
    return 48.0 * G**2 * M**2 / (c**4 * r**6)


def K_alpha(M: float, k: float) -> float:
    """
    Umbral crítico de curvatura del modelo alpha.

    K_alpha = (G^2 / c^4) * rho_alpha^2
    rho_alpha = k * rho(r_s)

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
    Longitud crítica L_alpha definida mediante:

        x(r) = K_sch / K_alpha = (L_alpha / r)^6

    Por tanto:

        L_alpha = [48 G^2 M^2 / (c^4 K_alpha)]^(1/6)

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
    Constante cosmológica efectiva del núcleo tipo de Sitter.

    En el centro:

        M_eff(r) ~ M * xi * (r/L_alpha)^3

    Entonces:

        f(r) = 1 - 2G M_eff(r)/(c^2 r)
             = 1 - [2GM xi/(c^2 L_alpha^3)] r^2

    Comparando con:

        f_dS(r) = 1 - (Lambda_eff/3) r^2

    obtenemos:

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
    Parámetro de Hubble efectivo asociado a Lambda_eff.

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


def scale_factor_de_sitter(t: np.ndarray, H: float, a0: float = 1.0) -> np.ndarray:
    """
    Factor de escala de una fase de Sitter:

        a(t) = a0 * exp(H t)

    Parámetros:
        t: array de tiempos [s]
        H: parámetro de Hubble [s^-1]
        a0: factor de escala inicial

    Devuelve:
        a(t)
    """
    return a0 * np.exp(H * t)


# ============================================================
# MODELO MADURO: MU_ALPHA Y F_ALPHA
# ============================================================

def smoothstep_c2(s):
    """
    Smoothstep quíntica C2:

        chi(s) = 6s^5 - 15s^4 + 10s^3

    Conecta suavemente 0 -> 1 con continuidad hasta segunda derivada.
    """
    return 6.0 * s**5 - 15.0 * s**4 + 10.0 * s**3


def chi_delta_from_x(x, Delta):
    """
    Función de transición por tramos en función de x = K/K_alpha.

    chi = 0                      si x <= 1
    chi = smoothstep_c2(s)        si 1 < x < 1 + Delta
    chi = 1                      si x >= 1 + Delta

    Parámetros:
        x: valor o array de K/K_alpha
        Delta: anchura de transición

    Devuelve:
        chi(x)
    """
    x = np.asarray(x, dtype=float)
    chi = np.zeros_like(x)

    mask_mid = (x > 1.0) & (x < 1.0 + Delta)
    mask_hi = x >= 1.0 + Delta

    chi[mask_hi] = 1.0

    if np.any(mask_mid):
        s = (x[mask_mid] - 1.0) / Delta
        chi[mask_mid] = smoothstep_c2(s)

    return chi


def x_ratio(M: float, r, k: float):
    """
    Cociente x = K_sch / K_alpha.

    Usamos la forma:

        x = (L_alpha/r)^6

    Parámetros:
        M: masa [kg]
        r: radio o array [m]
        k: factor crítico

    Devuelve:
        x
    """
    La = L_alpha(M, k)
    r = np.asarray(r, dtype=float)

    return (La / r) ** 6


def mu_alpha(M: float, r, k: float, Delta: float, xi: float):
    """
    Perfil de masa efectiva regularizada.

    Definición canónica:

        mu_alpha(x) = 1 - chi_delta(x) * [1 - xi*x^(-1/2)]

    Propiedades:
        - Exterior: x <= 1 -> chi = 0 -> mu = 1
        - Interior: x grande -> chi = 1 -> mu = xi*x^(-1/2)
        - Como x = (L/r)^6, entonces x^(-1/2) = (r/L)^3
        - Por tanto, mu ~ r^3 en el centro

    Parámetros:
        M: masa [kg]
        r: radio o array [m]
        k: factor crítico
        Delta: anchura transición
        xi: intensidad núcleo

    Devuelve:
        mu_alpha(r)
    """
    x = x_ratio(M, r, k)
    chi = chi_delta_from_x(x, Delta)

    return 1.0 - chi * (1.0 - xi * x**(-0.5))


def f_alpha(M: float, r, k: float, Delta: float, xi: float):
    """
    Función métrica madura:

        f_alpha(r) = 1 - 2G M_eff(r)/(c^2 r)
                   = 1 - r_s * mu_alpha(r) / r

    Parámetros:
        M: masa [kg]
        r: radio o array [m]
        k: factor crítico
        Delta: anchura transición
        xi: intensidad núcleo

    Devuelve:
        f_alpha(r)
    """
    rs = r_s(M)
    mu = mu_alpha(M, r, k, Delta, xi)

    return 1.0 - (rs * mu / r)


def f_de_sitter_core(M: float, r, k: float, xi: float):
    """
    Aproximación central tipo de Sitter:

        f_dS(r) = 1 - Lambda_eff r^2 / 3

    Parámetros:
        M: masa [kg]
        r: radio o array [m]
        k: factor crítico
        xi: intensidad núcleo

    Devuelve:
        f_dS(r)
    """
    Lam = Lambda_eff(M, k, xi)

    return 1.0 - (Lam * r**2 / 3.0)


# ============================================================
# INFORME NUMÉRICO DEL CASO BASE
# ============================================================

def print_base_report(M: float, k: float, Delta: float, xi: float):
    """
    Imprime un resumen físico del caso base.
    """
    rs = r_s(M)
    Ka = K_alpha(M, k)
    La = L_alpha(M, k)
    Lam = Lambda_eff(M, k, xi)
    H = H_alpha(M, k, xi)

    rho_h = rho_mean(M, rs)
    rho_a = k * rho_h

    print("\n============================================================")
    print("COSMOGÉNESIS ALPHA - REPORTE DEL CASO BASE")
    print("============================================================")
    print(f"M                         = {M:.6e} kg")
    print(f"M / M_sun                 = {M / M_sun:.6e}")
    print(f"k                         = {k:.6e}")
    print(f"Delta                     = {Delta:.6e}")
    print(f"xi                        = {xi:.6e}")
    print("------------------------------------------------------------")
    print(f"r_s                       = {rs:.6e} m")
    print(f"rho(r_s)                  = {rho_h:.6e} kg/m^3")
    print(f"rho_alpha                 = {rho_a:.6e} kg/m^3")
    print(f"K_alpha                   = {Ka:.6e} m^-4")
    print(f"L_alpha                   = {La:.6e} m")
    print(f"L_alpha / r_s             = {La / rs:.6e}")
    print("------------------------------------------------------------")
    print(f"Lambda_eff                = {Lam:.6e} m^-2")
    print(f"Lambda_obs referencia     = {LAMBDA_OBS:.6e} m^-2")
    print(f"Lambda_eff / Lambda_obs   = {Lam / LAMBDA_OBS:.6e}")
    print(f"H_alpha                   = {H:.6e} s^-1")
    print(f"1/H_alpha                 = {1.0 / H:.6e} s")
    print("============================================================\n")


# ============================================================
# ESTIMACIÓN DE MASA PARA LAMBDA OBSERVADA
# ============================================================

def estimate_mass_for_lambda_obs(k: float, xi: float = 1.0, lambda_target: float = LAMBDA_OBS):
    """
    Estima la masa necesaria para que Lambda_eff coincida con lambda_target.

    Como para k fijo L_alpha/r_s es aproximadamente constante,
    usamos:

        Lambda_eff = 3 xi / (gamma^3 r_s^2)

    donde:

        gamma = L_alpha/r_s

    Entonces:

        r_s = sqrt(3 xi / (gamma^3 Lambda_eff))

        M = r_s c^2 / (2G)

    Para obtener gamma, usamos una masa de referencia arbitraria.
    """
    M_ref = 10.0 * M_sun
    gamma = L_alpha(M_ref, k) / r_s(M_ref)

    rs_needed = np.sqrt(3.0 * xi / (gamma**3 * lambda_target))
    M_needed = rs_needed * c**2 / (2.0 * G)

    return M_needed, rs_needed, gamma


# ============================================================
# GRÁFICAS
# ============================================================

def plot_core_metric(M: float, k: float, Delta: float, xi: float):
    """
    Compara la función métrica alpha madura con la aproximación de Sitter
    cerca del centro.
    """
    rs = r_s(M)

    # Radios internos: desde 1e-4 r_s hasta 0.4 r_s
    r_values = np.logspace(-4, np.log10(0.4), 800) * rs

    f_a = f_alpha(M, r_values, k, Delta, xi)
    f_ds = f_de_sitter_core(M, r_values, k, xi)

    plt.figure(figsize=(10, 6))
    plt.plot(r_values / rs, f_a, label="Modelo α maduro")
    plt.plot(r_values / rs, f_ds, "--", label="Aproximación de Sitter central")
    plt.xscale("log")
    plt.xlabel(r"$r/r_s$")
    plt.ylabel(r"$f(r)$")
    plt.title("Núcleo regular: comparación con de Sitter")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_de_sitter_expansion(M: float, k: float, xi: float):
    """
    Simula una expansión de Sitter usando H_alpha.

    En vez de llegar a tiempos enormes, usamos la variable adimensional:

        tau = H_alpha * t

    Así:

        a(tau) = exp(tau)
    """
    H = H_alpha(M, k, xi)

    tau = np.linspace(0.0, 6.0, 600)
    t = tau / H

    a = scale_factor_de_sitter(t, H, a0=1.0)

    plt.figure(figsize=(10, 6))
    plt.plot(t, a)
    plt.xlabel("t [s]")
    plt.ylabel(r"$a(t)$")
    plt.title("Expansión tipo de Sitter generada por el núcleo α")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.plot(tau, a)
    plt.xlabel(r"$\tau = H_\alpha t$")
    plt.ylabel(r"$a(\tau)=e^\tau$")
    plt.title("Expansión de Sitter en tiempo adimensional")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_lambda_vs_mass(k: float, xi: float):
    """
    Barre masas y muestra cómo escala Lambda_eff.

    Para el modelo alpha maduro, Lambda_eff cae aproximadamente como M^-2.
    """
    masses_solar = np.logspace(-3, 25, 700)
    masses = masses_solar * M_sun

    lambdas = np.array([Lambda_eff(mass, k, xi) for mass in masses])

    M_needed, _, _ = estimate_mass_for_lambda_obs(k, xi, LAMBDA_OBS)

    plt.figure(figsize=(10, 6))
    plt.loglog(masses_solar, lambdas, label=r"$\Lambda_{\rm eff}(M)$")
    plt.axhline(LAMBDA_OBS, linestyle="--", label=r"$\Lambda_{\rm obs}$ referencia")
    plt.axvline(M_needed / M_sun, linestyle=":", label="M estimada para Lambda_obs")
    plt.xlabel(r"Masa [$M_\odot$]")
    plt.ylabel(r"$\Lambda_{\rm eff}$ [$m^{-2}$]")
    plt.title("Escala cosmológica efectiva del núcleo α")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_mass_effective_profile(M: float, k: float, Delta: float, xi: float):
    """
    Muestra cómo cae la masa efectiva hacia el centro.
    """
    rs = r_s(M)

    r_values = np.logspace(-4, np.log10(5.0), 1000) * rs
    mu_values = mu_alpha(M, r_values, k, Delta, xi)

    plt.figure(figsize=(10, 6))
    plt.plot(r_values / rs, mu_values)
    plt.axvline(1.0, linestyle="--", label=r"$r_s$")
    plt.axvline(L_alpha(M, k) / rs, linestyle=":", label=r"$L_\alpha$")
    plt.xscale("log")
    plt.xlabel(r"$r/r_s$")
    plt.ylabel(r"$M_{\rm eff}(r)/M$")
    plt.title("Perfil de masa efectiva regularizada")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_mass_effective_transition_zoom(M: float, k: float, Delta: float, xi: float):
    """
    Zoom lineal de la transición de masa efectiva cerca del horizonte.
    """
    rs = r_s(M)

    r_values = np.linspace(0.7, 1.1, 1000) * rs
    mu_values = mu_alpha(M, r_values, k, Delta, xi)

    plt.figure(figsize=(10, 6))
    plt.plot(r_values / rs, mu_values)
    plt.axvline(1.0, linestyle="--", label=r"$r_s$")
    plt.axvline(L_alpha(M, k) / rs, linestyle=":", label=r"$L_\alpha$")
    plt.xlabel(r"$r/r_s$")
    plt.ylabel(r"$M_{\rm eff}(r)/M$")
    plt.title("Zoom de la transición de masa efectiva")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

# ============================================================
# EJECUCIÓN PRINCIPAL
# ============================================================

if __name__ == "__main__":

    # 1. Reporte del caso base
    print_base_report(M, k, Delta, xi)
    plot_mass_effective_transition_zoom(M, k, Delta, xi)
    # 2. Estimación de masa para Lambda observada
    M_needed, rs_needed, gamma = estimate_mass_for_lambda_obs(k, xi, LAMBDA_OBS)

    print("============================================================")
    print("ESTIMACIÓN COSMOLÓGICA DE JUGUETE")
    print("============================================================")
    print("Si exigimos Lambda_eff ~ Lambda_obs:")
    print(f"gamma = L_alpha/r_s      = {gamma:.6e}")
    print(f"r_s necesario            = {rs_needed:.6e} m")
    print(f"M necesaria              = {M_needed:.6e} kg")
    print(f"M necesaria / M_sun      = {M_needed / M_sun:.6e}")
    print("============================================================\n")

    # 3. Valores de prueba en diferentes radios
    rs = r_s(M)

    print("============================================================")
    print("PERFIL INTERNO DEL MODELO")
    print("============================================================")

    for factor in [5.0, 2.0, 1.5, 1.1, 1.0, 0.9, 0.5, 0.1, 0.01, 0.001]:
        r = factor * rs
        mu = mu_alpha(M, r, k, Delta, xi)
        fval = f_alpha(M, r, k, Delta, xi)

        print(
            f"r = {factor:>7.4f} r_s | "
            f"mu = {mu: .6e} | "
            f"f_alpha = {fval: .6e}"
        )

    print("============================================================\n")

    # 4. Gráficas
    plot_mass_effective_profile(M, k, Delta, xi)
    plot_core_metric(M, k, Delta, xi)
    plot_de_sitter_expansion(M, k, xi)
    plot_lambda_vs_mass(k, xi)