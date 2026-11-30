import csv
from pathlib import Path

import numpy as np

# Reutilizamos funciones YA VALIDADAS del Paso 10.
import paso10_comparacion_modelos_regulares as p10


# ============================================================
# COSMOGÉNESIS ALPHA
# PASO 12 - BENCHMARK ESTRUCTURAL DEL MODELO ALPHA
# ============================================================
#
# ESTADO DE ESTE ARCHIVO
# ----------------------
# Reconstrucción reproducible del Paso 12 numérico original.
#
# El archivo histórico exacto no se conservó, pero sí:
#
#   - los resultados posteriores que dependían de él;
#   - los valores causales exactos del Paso 10;
#   - la auditoría de curvatura del Paso 14.
#
# Por tanto este script reconstruye el benchmark usando la misma
# formulación Alpha C2 y las funciones ya validadas del Paso 10.
#
# IMPORTANTE:
#   NO se intenta reproducir deliberadamente el antiguo pico global
#   de curvatura obtenido con métodos numéricos que después fueron
#   identificados como artefactos.
#
# La curvatura se calcula mediante stencil centrado de 5 puntos,
# método posteriormente contrastado con derivadas analíticas.
#
# ============================================================


# ============================================================
# CONFIGURACIÓN
# ============================================================

EPSILON = 1.0e-4

DELTA = 1.0
XI = 1.0

# Valor crítico refinado conservado por el Paso 10.
KCRIT_REFERENCE = 26.819100568477552

# Referencias históricas exactas del Paso 10 para epsilon=1e-4.
REF_YCRIT = 0.9907254840900954
REF_K = 26.8217824785344
REF_Y_MINUS = 0.9897766417199452
REF_Y_PLUS = 0.9916216671680824
REF_WIDTH = 0.0018450254481372497
REF_KAPPA_MINUS = 0.07330837265007162
REF_KAPPA_PLUS = 0.07121190780575344

# Resultado robusto establecido posteriormente por la auditoría.
REF_KHAT_MAX = 3.233172e4

# El Paso 12 histórico llegó a registrar aproximadamente este máximo
# global antes de la auditoría posterior.
#
# Se conserva SOLO como dato de trazabilidad y NO como criterio actual.
LEGACY_KHAT_TOTAL = 6.4595e4

# Stencil validado posteriormente.
DERIVATIVE_H = 1.0e-4

# Densidad radial dentro de la transición.
N_TRANSITION = 20000

OUTPUT_CSV = Path(__file__).with_name(
    "paso12_benchmark_estructural_resultados.csv"
)


# ============================================================
# MODELO ALPHA
# ============================================================

def f_alpha(y):
    """
    Modelo Alpha C2, Delta=1, xi=1 para el k casi crítico
    empleado en este Paso 12.
    """
    return p10.f_alpha_c2(
        y,
        KCRIT_REFERENCE * (1.0 + EPSILON),
        DELTA,
        XI,
    )


# ============================================================
# DERIVADAS ROBUSTAS DE 5 PUNTOS
# ============================================================

def derivative_first_5(func, x, h):
    """
    Primera derivada, stencil centrado de 5 puntos.
    """
    return (
        -func(x + 2.0 * h)
        + 8.0 * func(x + h)
        - 8.0 * func(x - h)
        + func(x - 2.0 * h)
    ) / (12.0 * h)


def derivative_second_5(func, x, h):
    """
    Segunda derivada, stencil centrado de 5 puntos.
    """
    return (
        -func(x + 2.0 * h)
        + 16.0 * func(x + h)
        - 30.0 * func(x)
        + 16.0 * func(x - h)
        - func(x - 2.0 * h)
    ) / (12.0 * h**2)


# ============================================================
# CURVATURA
# ============================================================

def kretschmann_hat(y, f, fp, fpp):
    """
    Escalar de Kretschmann adimensional:

        K_hat = K * r_s^4

    Para:

        ds² = -f dt² + dr²/f + r² dOmega²

    y = r/r_s:

        K_hat =
            f_yy²
            + 4 (f_y/y)²
            + 4 [(1-f)/y²]²
    """
    return (
        fpp**2
        + 4.0 * (fp / y) ** 2
        + 4.0 * ((1.0 - f) / y**2) ** 2
    )


# ============================================================
# TENSOR EFECTIVO ADIMENSIONAL
# ============================================================

def effective_stress_hat(y, f, fp, fpp):
    """
    Tensor efectivo salvo un factor global positivo.

    rho_hat =
        (1 - f - y f_y) / y²

    p_r_hat = -rho_hat

    p_t_hat =
        f_y/y + f_yy/2

    Para estudiar signos y condiciones de energía el factor
    multiplicativo global no afecta a la clasificación.
    """
    rho = (1.0 - f - y * fp) / y**2
    pr = -rho
    pt = fp / y + 0.5 * fpp

    return rho, pr, pt


# ============================================================
# VALIDACIÓN NUMÉRICA
# ============================================================

def close_enough(value, reference, atol, rtol):
    return bool(
        np.isclose(
            value,
            reference,
            atol=atol,
            rtol=rtol,
        )
    )


def main():

    print()
    print("============================================================")
    print("COSMOGÉNESIS ALPHA - PASO 12")
    print("BENCHMARK ESTRUCTURAL DEL MODELO ALPHA")
    print("============================================================")
    print("Estado: reconstrucción reproducible del Paso 12 numérico")
    print("Modelo: Alpha C2, Delta=1, xi=1")
    print(f"epsilon                         = {EPSILON:.12e}")
    print("============================================================")

    # --------------------------------------------------------
    # 1. Punto crítico
    # --------------------------------------------------------

    ycrit, fcrit = p10.find_minimum_f(
        p10.f_alpha_c2,
        KCRIT_REFERENCE,
    )

    k_case = KCRIT_REFERENCE * (1.0 + EPSILON)

    print()
    print("------------------------------------------------------------")
    print("1. PUNTO CRÍTICO Y CASO CUASI-CRÍTICO")
    print("------------------------------------------------------------")
    print(f"kcrit                           = {KCRIT_REFERENCE:.15e}")
    print(f"ycrit                           = {ycrit:.15e}")
    print(f"fcrit                           = {fcrit:+.15e}")
    print(f"k(epsilon=1e-4)                 = {k_case:.15e}")

    # --------------------------------------------------------
    # 2. Horizontes y mínimo
    # --------------------------------------------------------

    model = next(
        model
        for model in p10.MODELS
        if model["name"] == "Alpha_C2"
    )

    row = p10.analyze_model_case(
        model,
        KCRIT_REFERENCE,
        ycrit,
        fcrit,
        EPSILON,
    )

    print()
    print("------------------------------------------------------------")
    print("2. ESTRUCTURA CAUSAL")
    print("------------------------------------------------------------")
    print(f"y_min                            = {row['y_min']:.15e}")
    print(f"f_min                            = {row['f_min']:+.15e}")
    print(f"r_minus/r_s                      = {row['y_minus']:.15e}")
    print(f"r_plus/r_s                       = {row['y_plus']:.15e}")
    print(f"width/r_s                        = {row['width']:.15e}")
    print(f"kappa_minus/kappa_Schw           = {row['gamma_minus_over_schw']:.15e}")
    print(f"kappa_plus/kappa_Schw            = {row['gamma_plus_over_schw']:.15e}")

    # --------------------------------------------------------
    # 3. Región de transición Alpha
    # --------------------------------------------------------

    Lbar = p10.alpha_L_over_rs(k_case)

    # x=(L/y)^6
    #
    # inicio transición:
    #   x=1   -> y=Lbar
    #
    # transición completamente activa:
    #   x=1+Delta
    #
    y_transition_start = Lbar
    y_transition_full = (
        Lbar / (1.0 + DELTA) ** (1.0 / 6.0)
    )

    print()
    print("------------------------------------------------------------")
    print("3. ESCALA Y CAPA DE TRANSICIÓN")
    print("------------------------------------------------------------")
    print(f"L_alpha/r_s                      = {Lbar:.15e}")
    print(f"y transición completa            = {y_transition_full:.15e}")
    print(f"y inicio transición              = {y_transition_start:.15e}")

    # Evitamos evaluar el stencil justo sobre los empalmes.
    margin = 3.0 * DERIVATIVE_H

    y_transition = np.linspace(
        y_transition_full + margin,
        y_transition_start - margin,
        N_TRANSITION,
    )

    f_values = f_alpha(y_transition)

    fp_values = derivative_first_5(
        f_alpha,
        y_transition,
        DERIVATIVE_H,
    )

    fpp_values = derivative_second_5(
        f_alpha,
        y_transition,
        DERIVATIVE_H,
    )

    # --------------------------------------------------------
    # 4. Kretschmann
    # --------------------------------------------------------

    Khat = kretschmann_hat(
        y_transition,
        f_values,
        fp_values,
        fpp_values,
    )

    idx_kmax = int(np.nanargmax(Khat))

    Khat_transition_max = float(Khat[idx_kmax])
    y_Khat_max = float(y_transition[idx_kmax])

    # Núcleo profundo:
    #
    # f = 1 - a y²
    # a = xi/Lbar³
    #
    # K_hat(de Sitter) = 24 a²
    a_core = XI / Lbar**3
    Khat_core = 24.0 * a_core**2

    # Exterior exacto Schwarzschild:
    #
    # K_hat = 12/y^6
    #
    # el mayor valor exterior ocurre en el comienzo exterior,
    # es decir, y=Lbar.
    Khat_exterior_start = 12.0 / Lbar**6

    # Con los métodos robustos el máximo físico global debe estar
    # en la transición.
    Khat_full_robust = max(
        Khat_transition_max,
        Khat_core,
        Khat_exterior_start,
    )

    print()
    print("------------------------------------------------------------")
    print("4. CURVATURA ROBUSTA")
    print("------------------------------------------------------------")
    print(f"K_hat máximo transición          = {Khat_transition_max:.12e}")
    print(f"y del máximo K_hat               = {y_Khat_max:.12e}")
    print(f"K_hat núcleo de Sitter           = {Khat_core:.12e}")
    print(f"K_hat exterior en L_alpha        = {Khat_exterior_start:.12e}")
    print(f"K_hat máximo global robusto      = {Khat_full_robust:.12e}")
    print()
    print("Referencia histórica NO vigente:")
    print(f"K_hat total antiguo Paso 12      ≈ {LEGACY_KHAT_TOTAL:.12e}")
    print("Este valor no se usa como criterio de validación.")

    # --------------------------------------------------------
    # 5. Tensor efectivo y condiciones de energía
    # --------------------------------------------------------

    rho, pr, pt = effective_stress_hat(
        y_transition,
        f_values,
        fp_values,
        fpp_values,
    )

    # La radial NEC está saturada analíticamente:
    # rho + pr = 0
    radial_nec_residual = np.max(np.abs(rho + pr))

    nec_t = (rho + pt) >= 0.0
    wec = (rho >= 0.0) & nec_t
    dec = (rho >= 0.0) & (rho >= np.abs(pt))
    sec = nec_t & (pt >= 0.0)

    frac_nec = float(np.mean(nec_t))
    frac_wec = float(np.mean(wec))
    frac_dec = float(np.mean(dec))
    frac_sec = float(np.mean(sec))

    print()
    print("------------------------------------------------------------")
    print("5. CONDICIONES DE ENERGÍA EN LA TRANSICIÓN")
    print("------------------------------------------------------------")
    print("Protocolo:")
    print("  malla uniforme en y")
    print("  transición completa x in (1, 1+Delta)")
    print("  stencil de 5 puntos")
    print()
    print(f"max |rho + p_r|                 = {radial_nec_residual:.12e}")
    print(f"fracción NEC tangencial         = {frac_nec:.6f}")
    print(f"fracción WEC                    = {frac_wec:.6f}")
    print(f"fracción DEC                    = {frac_dec:.6f}")
    print(f"fracción SEC                    = {frac_sec:.6f}")
    print()
    print("NOTA:")
    print("Estas fracciones dependen del protocolo de muestreo.")
    print("No se usan como ancla histórica exacta para validar Paso 12.")

    # --------------------------------------------------------
    # 6. Exterior Schwarzschild exacto
    # --------------------------------------------------------

    y_ext = np.linspace(
        Lbar,
        5.0,
        20000,
    )

    f_alpha_ext = p10.f_alpha_c2(
        y_ext,
        k_case,
        DELTA,
        XI,
    )

    f_schw_ext = 1.0 - 1.0 / y_ext

    exterior_deviation = float(
        np.max(
            np.abs(
                f_alpha_ext - f_schw_ext
            )
        )
    )

    print()
    print("------------------------------------------------------------")
    print("6. EXTERIOR SCHWARZSCHILD")
    print("------------------------------------------------------------")
    print(f"max |f_alpha-f_Schw| exterior   = {exterior_deviation:.12e}")

    # --------------------------------------------------------
    # 7. Validación contra referencias conservadas
    # --------------------------------------------------------

    tests = {
        "k": close_enough(
            k_case,
            REF_K,
            atol=1e-12,
            rtol=1e-12,
        ),
        "ycrit": close_enough(
            ycrit,
            REF_YCRIT,
            atol=5e-8,
            rtol=5e-8,
        ),
        "r_minus": close_enough(
            row["y_minus"],
            REF_Y_MINUS,
            atol=5e-10,
            rtol=5e-10,
        ),
        "r_plus": close_enough(
            row["y_plus"],
            REF_Y_PLUS,
            atol=5e-10,
            rtol=5e-10,
        ),
        "width": close_enough(
            row["width"],
            REF_WIDTH,
            atol=5e-10,
            rtol=5e-10,
        ),
        "kappa_minus": close_enough(
            row["gamma_minus_over_schw"],
            REF_KAPPA_MINUS,
            atol=5e-8,
            rtol=5e-8,
        ),
        "kappa_plus": close_enough(
            row["gamma_plus_over_schw"],
            REF_KAPPA_PLUS,
            atol=5e-8,
            rtol=5e-8,
        ),
        "Khat_max": close_enough(
            Khat_full_robust,
            REF_KHAT_MAX,
            atol=5.0,
            rtol=5e-4,
        ),
        "exterior_exact": exterior_deviation < 1e-13,
    }

    print()
    print("============================================================")
    print("7. VALIDACIÓN DEL PASO 12 RECUPERADO")
    print("============================================================")

    for name, passed in tests.items():
        state = "PASS" if passed else "FAIL"
        print(f"{name:20s}: {state}")

    validation_passed = all(tests.values())

    print("------------------------------------------------------------")

    if validation_passed:
        print("RESULTADO GLOBAL: PASS")
        print("El Paso 12 reconstruido reproduce las anclas numéricas.")
    else:
        print("RESULTADO GLOBAL: FAIL")
        print("NO debe considerarse recuperado todavía.")

    print("============================================================")

    # --------------------------------------------------------
    # 8. Guardar CSV
    # --------------------------------------------------------

    result = {
        "reconstruction_status": "reconstructed_not_byte_identical",
        "epsilon": EPSILON,
        "Delta": DELTA,
        "xi": XI,
        "kcrit": KCRIT_REFERENCE,
        "k": k_case,
        "L_alpha_over_rs": Lbar,
        "ycrit": ycrit,
        "fcrit": fcrit,
        "y_min": row["y_min"],
        "f_min": row["f_min"],
        "r_minus_over_rs": row["y_minus"],
        "r_plus_over_rs": row["y_plus"],
        "width_over_rs": row["width"],
        "kappa_minus_over_schw": row["gamma_minus_over_schw"],
        "kappa_plus_over_schw": row["gamma_plus_over_schw"],
        "transition_y_full": y_transition_full,
        "transition_y_start": y_transition_start,
        "Khat_transition_max": Khat_transition_max,
        "Khat_max_y": y_Khat_max,
        "Khat_core": Khat_core,
        "Khat_exterior_start": Khat_exterior_start,
        "Khat_full_robust": Khat_full_robust,
        "legacy_Khat_total_not_validated": LEGACY_KHAT_TOTAL,
        "NEC_transition_fraction_uniform_y": frac_nec,
        "WEC_transition_fraction_uniform_y": frac_wec,
        "DEC_transition_fraction_uniform_y": frac_dec,
        "SEC_transition_fraction_uniform_y": frac_sec,
        "exterior_max_abs_deviation": exterior_deviation,
        "validation_passed": validation_passed,
    }

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(result.keys()),
        )

        writer.writeheader()
        writer.writerow(result)

    print()
    print(f"CSV guardado en:")
    print(OUTPUT_CSV.resolve())
    print()

    print("============================================================")
    print("LECTURA DEL PASO 12")
    print("============================================================")
    print("1. Se reproduce la geometría cuasi-extremal Alpha C2.")
    print("2. La región atrapada es extremadamente estrecha.")
    print("3. La gravedad superficial interna está suprimida cerca del crítico.")
    print("4. El máximo físico de curvatura se localiza en la transición.")
    print("5. El núcleo de Sitter permanece regular.")
    print("6. El exterior Schwarzschild es exacto por construcción.")
    print("7. Las condiciones de energía son más delicadas en la transición.")
    print("============================================================")
    print()


if __name__ == "__main__":
    main()
