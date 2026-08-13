import numpy as np

# =========================
# CONFIGURACIÓN
# =========================
PRINT_SIMULACION = True   # 🔥 ponlo en True si quieres ver todo el detalle
GUARDAR_ARCHIVO = True     # 🔥 guarda resultados en txt

# =========================
# CONSTANTES
# =========================
G = 6.67430e-11
c = 299792458

M = 5.972e30
beta = 8

# =========================
# RADIO SCHWARZSCHILD
# =========================
r_s = 2 * G * M / c**2

# =========================
# ENERGÍA
# =========================
E = 1.0

# =========================
# CURVATURA
# =========================
def curvatura(r):
    return (G**2 * M**2) / (c**4 * r**6)

def dK_dr(r):
    K = curvatura(r)
    return -6 * K / r

# =========================
# K_ALPHA
# =========================
def K_alpha():
    return curvatura(1.01 * r_s)

# =========================
# SIGMOIDE
# =========================
def m(r):
    K = curvatura(r)
    Ka = K_alpha()
    x = K / Ka

    if x > 50:
        return 0.0
    elif x < -50:
        return 1.0

    return 1 / (1 + np.exp(beta * (x - 1)))

def dm_dr(r):
    K = curvatura(r)
    Ka = K_alpha()
    val = m(r)
    dK = dK_dr(r)

    return -beta * val * (1 - val) * (dK / Ka)

# =========================
# A(r)
# =========================
def A(r):
    return 1 - r_s / r

def dA_dr(r):
    return r_s / r**2

# =========================
# POTENCIAL
# =========================
def V_eff(r):
    return A(r) * m(r)

def dV_dr(r):
    return dA_dr(r) * m(r) + A(r) * dm_dr(r)

# =========================
# DINÁMICA
# =========================
def dr_dtau(r, E):
    val = E**2 - V_eff(r)
    if val < 0:
        val = 0
    return np.sqrt(val)

def d2r_dtau2(r):
    return -0.5 * dV_dr(r)

# =========================
# PRESIÓN RADIAL
# =========================
def presion_radial(r):
    return -dV_dr(r)

# =========================
# FUNCION PARA LOG
# =========================
output = []

def log(txt):
    print(txt)
    if GUARDAR_ARCHIVO:
        output.append(txt)

# =========================
# TEST PROFUNDO
# =========================
log("\n=== TEST PROFUNDO ===\n")

factores = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.1, 0.01]

for f in factores:
    r = f * r_s

    v = dr_dtau(r, E)
    a = d2r_dtau2(r)
    pot = V_eff(r)
    p = presion_radial(r)

    log(f"r = {f:.3f} r_s")
    log(f"  V_eff = {pot:.6e}")
    log(f"  dr/dτ = {v:.6e}")
    log(f"  d²r/dτ² = {a:.6e}")
    log(f"  presión radial ~ {p:.6e}")
    log("")

# =========================
# ZONA PROFUNDA (CLAVE)
# =========================
log("\n=== ZONA PROFUNDA ===\n")

profundos = [0.5, 0.3, 0.1, 0.01]

for f in profundos:
    r = f * r_s

    v = dr_dtau(r, E)
    a = d2r_dtau2(r)
    pot = V_eff(r)
    p = presion_radial(r)

    log(f"r = {f:.3f} r_s")
    log(f"  V_eff = {pot:.6e}")
    log(f"  dr/dτ = {v:.6e}")
    log(f"  d²r/dτ² = {a:.6e}")
    log(f"  presión radial ~ {p:.6e}")
    log("")

# =========================
# SIMULACIÓN INTERIOR
# =========================
log("\n=== SIMULACIÓN INTERIOR (RESUMIDA) ===\n")

tau = 0.0
dr = -0.0005 * r_s
r = 1.0 * r_s

resumen = []

for i in range(200):

    v = dr_dtau(r, E)
    a = d2r_dtau2(r)
    p = presion_radial(r)

    if v != 0:
        dtau = abs(dr / v)
    else:
        dtau = 0

    tau += dtau

    # 🔥 solo guardamos algunos puntos clave
    if i % 20 == 0:
        log(f"r = {r/r_s:.6f} r_s | v = {v:.6e} | a = {a:.6e}")

    resumen.append((r/r_s, v, a, p))

    r += dr

    if r <= 0.01 * r_s:
        break

# =========================
# GUARDAR ARCHIVO
# =========================
if GUARDAR_ARCHIVO:
    with open("resultado_simulacion.txt", "w", encoding="utf-8") as f:
        for line in output:
            f.write(line + "\n")

    print("\n📁 Resultados guardados en resultado_simulacion.txt")