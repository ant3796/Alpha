import numpy as np

# ============================================
# CONSTANTES FÍSICAS
# ============================================

G = 6.67430e-11
c = 299792458

# ============================================
# FUNCIONES BASE
# ============================================

def radio_schwarzschild(M):
    return (2 * G * M) / c**2

def volumen(r):
    return (4/3) * np.pi * r**3

def densidad(M, r):
    return M / volumen(r)

def curvatura(M, r):
    return (G**2 * M**2) / (c**4 * r**6)

# ============================================
# FUNCIÓN PARA ENCONTRAR r_alpha
# ============================================

def encontrar_r_alpha(M, k_factor=5):

    r_s = radio_schwarzschild(M)

    # Densidad en el horizonte
    rho_horizonte = densidad(M, r_s)

    # Densidad crítica
    rho_alpha = k_factor * rho_horizonte

    # K_alpha físico (derivado)
    K_alpha = (G**2 / c**4) * rho_alpha**2

    # Barrido fino de radios
    factores = np.linspace(2.0, 0.5, 10000)
    r_values = factores * r_s

    for r in r_values:
        K = curvatura(M, r)

        if K >= K_alpha:
            return r, r_s, r / r_s

    return None, r_s, None

# ============================================
# MASAS A TESTEAR
# ============================================

masas = [
    10 * 1.989e30,          # estrella
    1e6 * 1.989e30,         # SMBH pequeño
    1e9 * 1.989e30          # SMBH gigante
]

# ============================================
# EJECUCIÓN
# ============================================

print("\n=== TEST LEY DE ESCALA ===")

for M in masas:

    r_alpha, r_s, ratio = encontrar_r_alpha(M)

    print("\n-----------------------------------")
    print(f"Masa: {M:.3e} kg")
    print(f"Radio Schwarzschild: {r_s:.3e} m")

    if r_alpha is not None:
        print(f"r_alpha: {r_alpha:.3e} m")
        print(f"r_alpha / r_s: {ratio:.6f}")
    else:
        print("No se encontró colapso")