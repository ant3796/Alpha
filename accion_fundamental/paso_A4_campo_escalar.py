"""
COSMOGÉNESIS ALPHA - BÚSQUEDA DE ACCIÓN FUNDAMENTAL
PASO A4 - Ruta alternativa: ¿puede un campo escalar generar Alpha?

    S = ∫ √(-g) [ R/(16π) + P(X, φ) ] d^4x ,   X = -(1/2) g^{μν} ∂_μφ ∂_νφ

P(X,φ) incluye: escalar canónico (P = X - V), fantasma (P = -X - V) y
k-essence general.

RESULTADO QUE SE DEMUESTRA (sympy):
  1. Para la métrica general ds² = -A dt² + dr²/B + r² dΩ²:
         G^t_t - G^r_r = -(B/r) (A'/A - B'/B)
     En Alpha A = B = f  =>  G^t_t = G^r_r  =>  T^t_t = T^r_r.
  2. Para un escalar estático φ(r):  T^t_t - T^r_r = -P_X B φ'².
  3. Por tanto  P_X φ'² = 0  en todo punto donde B ≠ 0:
       - o φ' = 0 (campo constante: T = P g, solo una constante cosmológica),
       - o P_X = 0 sobre la solución (k-essence degenerado, sin dinámica).
     En ambos casos T^μ_ν = P δ^μ_ν con P constante en r por la
     conservación ∇_μT^μ_ν = 0  ->  solo de Sitter / Schwarzschild-de Sitter.
     NO se puede generar la transición de Alpha.
  4. Se comprueba numéricamente que la transición Alpha requiere ρ' ≠ 0
     (no es una constante cosmológica), cerrando el argumento.

SALIDAS CONOCIDAS (no implementadas aquí, cambian el modelo):
  - Métrica con función de área distinta de r² (Bronnikov-Fabris 2006):
    ds² = -A du² + du²/A + r(u)² dΩ²; ya no es la métrica Alpha.
  - Escalar + NED combinados, escalares con dependencia temporal
    (φ = v t + ψ(r)), acoplamiento no mínimo (Horndeski), mimético...
    Todas introducen más estructura que la propia NED del Paso A2.

Ejecución: python paso_A4_campo_escalar.py
"""
import numpy as np
import sympy as sp

from alpha_perfiles import PerfilAlpha

t, r, th, ph = sp.symbols("t r theta phi", real=True)
coords = [t, r, th, ph]
A = sp.Function("A")(r)
B = sp.Function("B")(r)
phi = sp.Function("phi")(r)
checks = []


def check(label, ok):
    checks.append((label, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {label}")


g = sp.diag(-A, 1 / B, r**2, r**2 * sp.sin(th) ** 2)
ginv = g.inv()
n = 4
Gam = [[[sp.simplify(sum(ginv[a, d] * (sp.diff(g[d, b], coords[c]) + sp.diff(g[d, c], coords[b])
                                      - sp.diff(g[b, c], coords[d])) for d in range(n)) / 2)
         for c in range(n)] for b in range(n)] for a in range(n)]


def Riem(a, b, c, d):
    e = sp.diff(Gam[a][b][d], coords[c]) - sp.diff(Gam[a][b][c], coords[d])
    e += sum(Gam[a][c][k] * Gam[k][b][d] - Gam[a][d][k] * Gam[k][b][c] for k in range(n))
    return e


Ric = sp.Matrix(n, n, lambda b, d: sp.simplify(sum(Riem(a, b, a, d) for a in range(n))))
Rs = sp.simplify(sum(ginv[a, b] * Ric[a, b] for a in range(n) for b in range(n)))
G = sp.simplify(ginv * Ric - sp.eye(n) * Rs / 2)

diffG = sp.simplify(G[0, 0] - G[1, 1])
print("G^t_t - G^r_r =", sp.factor(diffG))
check("G^t_t - G^r_r = -(B/r)(A'/A - B'/B)",
      sp.simplify(diffG + B / r * (sp.diff(A, r) / A - sp.diff(B, r) / B)) == 0)
check("Con A = B (caso Alpha): G^t_t = G^r_r",
      sp.simplify(diffG.subs(B, A).doit()) == 0)

# Tensor energía-momento de P(X, φ):  T_μν = P_X ∂_μφ ∂_νφ + g_μν P
PX, Pv = sp.symbols("P_X P")
dphi = sp.Matrix([0, sp.diff(phi, r), 0, 0])
T_dn = PX * dphi * dphi.T + g * Pv
T_mix = sp.simplify(ginv * T_dn)
dT = sp.simplify(T_mix[0, 0] - T_mix[1, 1])
print("T^t_t - T^r_r =", dT)
check("T^t_t - T^r_r = -P_X B φ'^2", sp.simplify(dT + PX * B * sp.diff(phi, r) ** 2) == 0)
X = sp.simplify(-sp.Rational(1, 2) * ginv[1, 1] * sp.diff(phi, r) ** 2)
check("X = -(1/2) B φ'^2 (estático, espacial)", sp.simplify(X + B * sp.diff(phi, r) ** 2 / 2) == 0)

print("\nConclusión algebraica: con A = B, las ecuaciones de Einstein exigen P_X φ'^2 = 0.")
print("  -> φ' = 0  o  P_X = 0 :  T^μ_ν = P δ^μ_ν ; ∇_μ T^μ_r = P' = 0  ->  P constante.")

# Conservación con T^μ_ν = P(r) δ^μ_ν:  ∇_μ T^μ_r = ∂_r P
Pr = sp.Function("Pf")(r)
Tm = sp.eye(4) * Pr
sqrtg = sp.sqrt(A / B) * r**2 * sp.sin(th)
cons_r = sp.simplify(sum(sp.diff(sqrtg * Tm[mu, 1], coords[mu]) for mu in range(4)) / sqrtg
                     - sum(Gam[l][1][mu] * Tm[mu, l] for mu in range(4) for l in range(4)))
check("∇_μ T^μ_r = P'(r) para T = P δ  ->  P debe ser constante", sp.simplify(cons_r - sp.diff(Pr, r)) == 0)

# La transición Alpha NO es una constante cosmológica: ρ̂ varía
P = PerfilAlpha(2, 1.0, 1.0, 1e-4)
yy = np.linspace(P.y_in, P.L, 2001)[1:-1]
rho = P.rho_hat(yy)
print(f"\nAlpha C2 Δ=1: en la transición ρ̂ varía entre {rho.min():.4f} y {rho.max():.4f}")
check("La transición Alpha tiene ρ' ≠ 0: no la puede generar ningún escalar P(X,φ) estático", np.ptp(rho) > 1e-3)

n_ok = sum(ok for _, ok in checks)
print(f"\nRESUMEN PASO A4: {n_ok}/{len(checks)} PASS")
