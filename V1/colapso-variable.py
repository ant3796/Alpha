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

def encontrar_r_alpha(M, k_factor):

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
            return r / r_s  # devolvemos ratio directamente

    return None

# ============================================
# GENERADOR DE 100 VALORES DE k
# ============================================

def generar_k_values():

    k_values = []

    # Valores lineales
    k_values.extend(np.linspace(1, 10, 40))

    # Valores logarítmicos
    k_values.extend(np.logspace(-1, 2, 40))

    # Constantes matemáticas interesantes
    k_values.extend([
        np.pi,
        np.e,
        np.sqrt(2),
        2*np.pi,
        np.pi**2,
        np.e**2
    ])

    # Rellenar hasta 100 valores
    while len(k_values) < 100:
        k_values.append(np.random.uniform(0.1, 100))

    return np.array(k_values[:100])


# ============================================
# MASA DE TEST (solo una, no hace falta más)
# ============================================

M = 1e6 * 1.989e30

# ============================================
# EJECUCIÓN
# ============================================

k_values = generar_k_values()

print("\n=== BARRIDO MASIVO DE k ===\n")

resultados = []

for k in k_values:

    ratio = encontrar_r_alpha(M, k)

    if ratio is not None:
        resultados.append((k, ratio))
        print(f"k = {k:.6f} → r_alpha/r_s = {ratio:.6f}")
    else:
        print(f"k = {k:.6f} → NO COLAPSO")


# ============================================
# ANÁLISIS GLOBAL
# ============================================

print("\n=== RESUMEN ===")

ratios = [r for k, r in resultados if r is not None]

if ratios:
    print(f"Min ratio: {min(ratios):.6f}")
    print(f"Max ratio: {max(ratios):.6f}")
    print(f"Media: {np.mean(ratios):.6f}")
else:
    print("No hubo colapsos en ningún caso")