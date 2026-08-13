import numpy as np

# ============================================
# CONFIGURACIÓN
# ============================================

PRINT_DETALLE = False   # True = imprime todo
NUM_PUNTOS_R = 120
NUM_BETAS = 40

# ============================================
# CONSTANTES
# ============================================

G = 6.67430e-11
c = 299792458

M = 5.972e30
k = 5

r_s = 2 * G * M / c**2

# ============================================
# FUNCIONES BASE
# ============================================

def curvatura(r):
    return (G**2 * M**2) / (c**4 * r**6)

def dK_dr(r):
    K = curvatura(r)
    return -6 * K / r

def densidad(r):
    return (3 * M) / (4 * np.pi * r**3)

def K_alpha():
    rho_h = densidad(r_s)
    rho_alpha = k * rho_h
    return (G**2 / c**4) * rho_alpha**2

# ============================================
# SIGMOIDE (tanh → más estable)
# ============================================

def m(r, beta):
    K = curvatura(r)
    Ka = K_alpha()
    x = K / Ka

    z = beta * (x - 1)

    # evitar overflow
    if z > 50:
        return 0.0
    elif z < -50:
        return 1.0
    else:
        return 0.5 * (1 - np.tanh(z))

def dm_dr(r, beta):
    K = curvatura(r)
    Ka = K_alpha()
    val = m(r, beta)
    dK = dK_dr(r)

    return -beta * val * (1 - val) * (dK / Ka)

def d2m_dr2(r, beta, h=1e-4):
    return (m(r+h, beta) - 2*m(r, beta) + m(r-h, beta)) / (h**2)

# ============================================
# MÉTRICA
# ============================================

def A(r):
    return 1 - r_s / r

def dA_dr(r):
    return r_s / r**2

def d2A_dr2(r):
    return -2 * r_s / r**3

# ============================================
# f(r) = A * m
# ============================================

def f(r, beta):
    return A(r) * m(r, beta)

def df_dr(r, beta):
    return dA_dr(r) * m(r, beta) + A(r) * dm_dr(r, beta)

def d2f_dr2(r, beta):
    return (
        d2A_dr2(r) * m(r, beta)
        + 2 * dA_dr(r) * dm_dr(r, beta)
        + A(r) * d2m_dr2(r, beta)
    )

# ============================================
# TENSOR EFECTIVO
# ============================================

def rho(r, beta):
    return (1 / (8 * np.pi * G)) * (1 - f(r, beta) - r * df_dr(r, beta)) / (r**2)

def p_r(r, beta):
    return (1 / (8 * np.pi * G)) * (f(r, beta) - 1 + r * df_dr(r, beta)) / (r**2)

def p_t(r, beta):
    return (1 / (8 * np.pi * G)) * (d2f_dr2(r, beta) / 2)

# ============================================
# DEC
# ============================================

def DEC_vals(r, beta):
    r0 = rho(r, beta)
    pr = p_r(r, beta)
    pt = p_t(r, beta)

    dec_r = r0 - abs(pr)
    dec_t = r0 - abs(pt)

    return dec_r, dec_t

def DEC_ok(r, beta):
    dec_r, dec_t = DEC_vals(r, beta)
    return (dec_r >= 0) and (dec_t >= 0)

# ============================================
# ANÁLISIS PARA UN β
# ============================================

def analizar_beta(beta, r_vals):

    validos = []
    regiones = []
    actual = []

    for r in r_vals:
        ok = DEC_ok(r, beta)
        validos.append(ok)

        if ok:
            actual.append(r / r_s)
        else:
            if len(actual) > 0:
                regiones.append(actual)
                actual = []

    if len(actual) > 0:
        regiones.append(actual)

    porcentaje = 100 * sum(validos) / len(validos)

    # región continua más grande
    region_max = None
    ancho_max = 0

    for reg in regiones:
        ancho = max(reg) - min(reg)
        if ancho > ancho_max:
            ancho_max = ancho
            region_max = (min(reg), max(reg))

    return porcentaje, region_max, ancho_max

# ============================================
# BARRIDO DE β
# ============================================

print("\n=== MAPA β vs DEC ===\n")

r_factors = np.linspace(1.2, 0.5, NUM_PUNTOS_R)
r_vals = r_factors * r_s

beta_values = np.linspace(1, 20, NUM_BETAS)

resultados = []

for beta in beta_values:

    porcentaje, region, ancho = analizar_beta(beta, r_vals)

    resultados.append((beta, porcentaje, region, ancho))

    print(f"β = {beta:.2f}")
    print(f"  % DEC válido: {porcentaje:.2f}%")

    if region:
        print(f"  Región válida: {region[0]:.3f} → {region[1]:.3f} r_s")
        print(f"  Anchura Δr: {ancho:.3f} r_s")
    else:
        print("  ❌ Sin región válida")

    print("")

# ============================================
# MEJOR β
# ============================================

mejor = max(resultados, key=lambda x: x[1])

print("\n=== RESULTADO FINAL ===\n")
print(f"β óptimo: {mejor[0]:.3f}")
print(f"Máximo cumplimiento DEC: {mejor[1]:.2f}%")

if mejor[2]:
    print(f"Mejor región: {mejor[2][0]:.3f} → {mejor[2][1]:.3f} r_s")
    print(f"Anchura: {mejor[3]:.3f} r_s")
else:
    print("Sin región válida incluso en óptimo")