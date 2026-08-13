import numpy as np

# =========================
# CONSTANTES
# =========================
G = 6.67430e-11
c = 299792458

M = 5.972e30   # masa ejemplo
k = 1          # ← usa SOLO un valor aquí

# =========================
# RADIO SCHWARZSCHILD
# =========================
r_s = 2 * G * M / c**2

# =========================
# DENSIDAD
# =========================
def densidad(r):
    return (3 * M) / (4 * np.pi * r**3)

# =========================
# CURVATURA
# =========================
def curvatura(r):
    return (G**2 * M**2) / (c**4 * r**6)

# =========================
# K_ALPHA FÍSICO
# =========================
def K_alpha():
    rho_h = densidad(r_s)
    rho_alpha = k * rho_h
    return (G**2 / c**4) * rho_alpha**2

# =========================
# SIGMOIDE GENERAL
# =========================
def m(r, beta):
    K = curvatura(r)
    Ka = K_alpha()
    x = K / Ka

    z = beta * (x - 1)

    if z > 50:
        return 0.0
    elif z < -50:
        return 1.0
    else:
        return 1 / (1 + np.exp(z))

# =========================
# TEST PRINCIPAL
# =========================
print("\n=== MODELO BASE ===\n")

for factor in [5, 2, 1.5, 1.2, 1.1, 1.05, 1.02, 1.01]:
    r = factor * r_s
    print(f"r = {factor:.3f} r_s | m = {m(r, 8):.6f}")

# =========================
# REGIÓN CRÍTICA
# =========================
def buscar_region_critica(beta):
    valores = np.linspace(1.5, 0.7, 1000)

    region = []

    for factor in valores:
        r = factor * r_s
        val = m(r, beta)

        if 0.1 < val < 0.9:
            region.append(factor)

    if len(region) == 0:
        return None, None

    return min(region), max(region)

r_min, r_max = buscar_region_critica(beta=8)

print("\n=== REGIÓN CRÍTICA ===")

if r_min:
    print(f"Desde {r_max:.4f} r_s hasta {r_min:.4f} r_s")
    print(f"Ancho Δr ≈ {r_max - r_min:.4f} r_s")
else:
    print("No hay transición completa")

def encontrar_punto(beta, target):

    a = 2.0
    b = 1.2

    for _ in range(60):  # bisección
        mid = (a + b) / 2
        val = m(mid * r_s, beta)

        if val > target:
            a = mid
        else:
            b = mid

    return mid


def delta_r(beta):

    try:
        r_09 = encontrar_punto(beta, 0.9)
        r_01 = encontrar_punto(beta, 0.1)
        return r_09 - r_01
    except:
        return None


print("\n=== Δr vs β (alta precisión) ===\n")

for beta in [2, 4, 6, 8, 10, 15, 20]:
    d = delta_r(beta)

    if d:
        print(f"β = {beta} → Δr ≈ {d:.8f} r_s")
    else:
        print(f"β = {beta} → fallo numérico")


# =========================
# 🔥 Δr vs β
# =========================
betas = [2, 4, 6, 8, 10, 15, 20]

print("\n=== Δr vs β ===\n")

for beta in betas:

    valores = np.linspace(1.5, 0.7, 100000)

    r_09 = None
    r_01 = None

    for factor in valores:
        r = factor * r_s
        val = m(r, beta)

        if r_09 is None and val < 0.9:
            r_09 = factor

        if r_01 is None and val < 0.1:
            r_01 = factor

    if r_09 and r_01:
        delta = r_09 - r_01
        print(f"β = {beta} → Δr ≈ {delta:.4f} r_s")
    else:
        print(f"β = {beta} → sin transición completa")