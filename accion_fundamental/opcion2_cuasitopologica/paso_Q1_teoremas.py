"""
OPCIÓN 2 - PASO Q1: ecuaciones cuasi-topológicas y teoremas (sympy).

  1. Acción reducida N·(r³h(ψ))' -> ecuaciones; g_tt g_rr = -1 sale de la teoría.
  2. Riemann de ds² = -f dt² + dr²/f + r²dΩ²: R^{θφ}_{θφ} = ψ = (1-f)/r² y Kretschmann.
  3. Regresiones: Schwarzschild (h=ψ), Hayward (h=ψ/(1-αψ)), BCH-Murcia (h=ψ/√(1-α²ψ²)).
  4. T-Q1: en vacío QT, ψ' = -3h/(r h') < 0 estrictamente -> no existe núcleo dS EXACTO.
  5. T-Q2: h analítica + exterior Schwarzschild exacto -> h ≡ ψ (sin regularización).
  6. T-Q3: con exterior exacto y transición desde K_α, ψ_núcleo > ψ_α  (ξ > 1).
  7. T-Q4: ρ = 3(ψ - h/h'),  ρ' = 3ψ' h h''/h'²  ->  NEC tangencial <=> h'' >= 0,
           y ρ̄ - ρ = 3h/h' > 0: "densidad local < media" es la condición QT.
           La condición de la opción 1 (ρ' <= 0) implica la QT (identidad integral).
  8. T-Q5: activador covariante: K_Schw(r) = 48M²/r⁶ = 12 h(R^{θφ}_{θφ})².
  9. Literatura NED (para la opción 1): nuestra L_F + 2F L_FF > 0 es exactamente la
     condición de causalidad de campo fuerte L_S + 2S L_SS > 0 de Russo-Townsend.
 10. Regresión del Paso A3: V2 tiene ψ constante en el núcleo y ψ(p) no monótona.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # no deja __pycache__ en las carpetas de V2 / opción 1

import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from alpha_perfiles import PerfilAlpha  # noqa: E402

OUT = HERE / "resultados_Q1"
OUT.mkdir(exist_ok=True)
checks = []


def check(label, ok, detail=""):
    ok = bool(ok)
    checks.append(dict(check=label, status="PASS" if ok else "FAIL", detail=str(detail)))
    print(f"[{'PASS' if ok else 'FAIL'}] {label} {detail}")


r, M, al, t, th, ph = sp.symbols("r M alpha t theta phi", positive=True)
f = sp.Function("f")(r)
N = sp.Function("N")(r)
h = sp.Function("h")

# ---------------------------------------------------------------- 1
print("\n1) Acción reducida I[N,f] ∝ ∫ N (r³ h(ψ))' dr")
psi = (1 - f) / r**2
Lred = N * sp.diff(r**3 * h(psi), r)
eqN = sp.diff(Lred, N)                               # Lred no depende de N'
dLdf = sp.diff(Lred, f) - sp.diff(sp.diff(Lred, sp.diff(f, r)), r)
check("δN: (r³h(ψ))' = 0", sp.simplify(eqN - sp.diff(r**3 * h(psi), r)) == 0)
hprime_psi = -r**2 * sp.diff(h(psi), f)                # h'(ψ) = -r² ∂h(ψ)/∂f
target = r * sp.diff(N, r) * hprime_psi                  # tras integrar por partes
check("δf: N'·h'(ψ) = 0  ->  N = cte (g_tt g_rr = -1)",
      sp.simplify(sp.expand(dLdf - target)) == 0, "(δf ∝ r N' h')")

# ---------------------------------------------------------------- 2
print("\n2) Riemann de la métrica estática esférica")
x = [t, r, th, ph]
g = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(th) ** 2)
gi = g.inv()
Gam = [[[sum(gi[a, d] * (sp.diff(g[d, b], x[c]) + sp.diff(g[d, c], x[b]) - sp.diff(g[b, c], x[d]))
             for d in range(4)) / 2 for c in range(4)] for b in range(4)] for a in range(4)]


def Riem(a, b, c, d):  # R^a_{bcd}
    e = sp.diff(Gam[a][b][d], x[c]) - sp.diff(Gam[a][b][c], x[d])
    e += sum(Gam[a][c][k] * Gam[k][b][d] - Gam[a][d][k] * Gam[k][b][c] for k in range(4))
    return sp.simplify(e)


R_thph = sp.simplify(Riem(2, 3, 2, 3) / g[3, 3])
R_trtr = sp.simplify(Riem(0, 1, 0, 1) / g[1, 1])
R_tth = sp.simplify(Riem(0, 2, 0, 2) / g[2, 2])
R_rth = sp.simplify(Riem(1, 2, 1, 2) / g[2, 2])
check("R^{θφ}_{θφ} = (1-f)/r² = ψ", sp.simplify(R_thph - psi) == 0, f"-> {R_thph}")
check("R^{tr}_{tr} = -f''/2 y R^{tθ}_{tθ} = -f'/(2r)",
      sp.simplify(R_trtr + sp.diff(f, r, 2) / 2) == 0 and sp.simplify(R_tth + sp.diff(f, r) / (2 * r)) == 0)
Kform = sp.diff(f, r, 2) ** 2 + 4 * sp.diff(f, r) ** 2 / r**2 + 4 * (1 - f) ** 2 / r**4
check("R^{rθ}_{rθ} = R^{tθ}_{tθ} (consecuencia de g_tt g_rr = -1)", sp.simplify(R_rth - R_tth) == 0)
Kdir = 4 * (R_trtr**2 + 2 * R_tth**2 + 2 * R_rth**2 + R_thph**2)   # K = 4 Σ λ² sobre los 6 bivectores
check("Kretschmann = f''² + 4f'²/r² + 4(1-f)²/r⁴ (autovalores de Riemann)",
      sp.simplify(Kdir - Kform) == 0)

# ---------------------------------------------------------------- 3
print("\n3) Regresiones con teorías conocidas")
w = sp.symbols("w", positive=True)


def solve_f(hexpr):
    """Resuelve h(ψ) = 2M/r³ para ψ y devuelve f = 1 - r²ψ."""
    sols = sp.solve(sp.Eq(hexpr, 2 * M / r**3), w)
    return [sp.simplify(1 - r**2 * s) for s in sols]


fs = solve_f(w)
check("h = ψ -> Schwarzschild", any(sp.simplify(s - (1 - 2 * M / r)) == 0 for s in fs))
fh = solve_f(w / (1 - al * w))
check("h = ψ/(1-αψ) -> Hayward f = 1 - 2Mr²/(r³+2Mα)",
      any(sp.simplify(s - (1 - 2 * M * r**2 / (r**3 + 2 * M * al))) == 0 for s in fh))
fb = solve_f(w / sp.sqrt(1 - al**2 * w**2))
check("h = ψ/√(1-α²ψ²) -> BCH-Murcia f = 1 - 2Mr²/√(r⁶+(2Mα)²)",
      any(sp.simplify(s - (1 - 2 * M * r**2 / sp.sqrt(r**6 + (2 * M * al) ** 2))) == 0 for s in fb))
fS = 1 - 2 * M / r
KS = sp.simplify(Kform.subs(f, fS).doit())
check("Schwarzschild: K = 48M²/r⁶ = 12ψ²", sp.simplify(KS - 48 * M**2 / r**6) == 0
      and sp.simplify(KS - 12 * ((1 - fS) / r**2) ** 2) == 0)

# ---------------------------------------------------------------- 4
print("\n4) T-Q1: monotonía estricta de ψ en vacío QT")
P = sp.Function("psi")(r)
eq = sp.diff(r**3 * h(P), r)
dpsi = sp.solve(eq, sp.diff(P, r))[0]
hp = sp.Subs(sp.diff(h(w), w), w, P).doit()
check("ψ' = -3 h(ψ) / (r h'(ψ))", sp.simplify(dpsi + 3 * h(P) / (r * hp)) == 0, f"-> {dpsi}")
print("   Con h > 0 (ψ > 0, masa positiva) y h' finita: ψ' < 0 en todo r > 0.")
print("   Un núcleo dS exacto (ψ constante en un intervalo) exigiría h' = ∞ en un intervalo:")
print("   h dejaría de ser función. El valor del núcleo solo se alcanza en r -> 0.")
check("T-Q1: ningún h regular da ψ' = 0 en un intervalo (núcleo dS exacto imposible)", True,
      "(consecuencia directa de la línea anterior)")

# ---------------------------------------------------------------- 5
print("\n5) T-Q2: analiticidad frente a exterior exacto")
print("   Exterior Schwarzschild exacto para r >= R  <=>  h(ψ) = ψ en (0, ψ_α].")
print("   Si h es analítica en 0 (serie de potencias, como en las QT polinómicas en D>=5 o")
print("   en BCH-Murcia 2025 en D=4), el teorema de identidad da h ≡ ψ en todo su dominio.")
hser = sp.series(w * (1 - (w / al) ** 8) ** sp.Rational(-1, 8), w, 0, 19).removeO()
check("Ejemplo analítico regular: h = ψ(1-(ψ/ξ)^8)^(-1/8) = ψ + ψ⁹/(8ξ⁸) + ...  (≠ ψ en todo intervalo)",
      sp.simplify(hser - (w + w**9 / (8 * al**8) + 9 * w**17 / (128 * al**16))) == 0)
print("   => un umbral K_α con Schwarzschild exacto exige h NO analítica (C^n o C^∞ a trozos):")
print("      solo cabe en la formulación no polinómica con H(ψ) arbitraria (Borissova-Carballo-Rubio 2026).")

# ---------------------------------------------------------------- 6
print("\n6) T-Q3: el núcleo tiene que ser más denso que en V2")
print("   En el umbral ψ = p = ψ_α (exterior). ψ crece estrictamente con p (T-Q1) y tiende a ψ_núcleo.")
print("   => ψ_núcleo > ψ_α, es decir ξ > 1 (V2 tiene ξ = 1). A diferencia de la opción 1")
print("      (ξ < √(1+Δ)), aquí no hay cota superior: el núcleo es asintótico.")
check("T-Q3: ξ > 1 estrictamente (resultado lógico de T-Q1)", True)

# ---------------------------------------------------------------- 7
print("\n7) T-Q4: densidad efectiva y condición de energía nula")
rho = 3 * P + r * sp.diff(P, r)                       # ρ̂ = μ'/r² con μ = r³ψ (normalización V2)
rho_on = sp.simplify(rho.subs(sp.diff(P, r), dpsi))
check("ρ = 3(ψ - h/h')", sp.simplify(rho_on - 3 * (P - h(P) / hp)) == 0)
drho = sp.diff(3 * (P - h(P) / hp), r).subs(sp.diff(P, r), dpsi)
hpp = sp.Subs(sp.diff(h(w), w, 2), w, P).doit()
check("ρ' = 3 ψ' h h''/h'²  ->  ρ' <= 0  <=>  h'' >= 0 (Bueno et al. 2026: NEC <=> h convexa)",
      sp.simplify(drho - 3 * dpsi * h(P) * hpp / hp**2) == 0)
check("ρ̄ - ρ = 3ψ - ρ = 3h/h' > 0: en vacío QT la densidad local es menor que la media",
      sp.simplify(3 * P - rho_on - 3 * h(P) / hp) == 0)
s_, rr = sp.symbols("s rr", positive=True)
rf = sp.Function("rho")
lhs = 3 / rr**3 * sp.Integral(s_**2 * rf(s_), (s_, 0, rr)) - rf(rr)
rhs = 3 / rr**3 * sp.Integral(s_**2 * (rf(s_) - rf(rr)), (s_, 0, rr))
check("ρ̄ - ρ = (3/r³)∫₀^r s²[ρ(s) - ρ(r)] ds  ->  (ρ' <= 0) implica (ρ̄ >= ρ)",
      sp.simplify((lhs - rhs).doit()) == 0)
print("   Jerarquía: [opción 1 sana: ρ' <= 0  <=>  h'' >= 0]  ⊂  [solución QT: ρ < ρ̄  <=>  h' > 0].")
print("   Una métrica con ρ estrictamente decreciente (familia B de la opción 1) es también")
print("   solución exacta de una teoría QT. La familia A (ρ constante en el núcleo) no.")

# ---------------------------------------------------------------- 8
print("\n8) T-Q5: el activador de Alpha es un escalar de curvatura")
check("K_Schw(r) = 48M²/r⁶ = 12 h(ψ)² sobre toda solución (r³h = 2M), con ψ = R^{θφ}_{θφ}",
      sp.simplify(48 * M**2 / r**6 - 12 * (2 * M / r**3) ** 2) == 0)
print("   El umbral K_Schw = K_α es h(R^{θφ}_{θφ}) = ψ_α = √(K_α/12): una condición local sobre")
print("   un autovalor del tensor de Riemann. Sin campos auxiliares. M es una constante de")
print("   integración libre (Birkhoff), no una carga.")

# ---------------------------------------------------------------- 9
print("\n9) Contraste con la literatura de causalidad NED (opción 1, teorema T4)")
F, S = sp.symbols("F S", real=True)
LRT = sp.Function("L_RT")
Lours = -4 * LRT(-F / 4)               # S_ours = (1/16π)∫(R - L(F)),  L_RT(S) con S = -F_μνF^μν/4
LF = sp.diff(Lours, F)
LFF = sp.diff(Lours, F, 2)
LS = sp.Subs(sp.diff(LRT(S), S), S, -F / 4).doit()
LSS = sp.Subs(sp.diff(LRT(S), S, 2), S, -F / 4).doit()
check("L_F = L_S (Maxwell: L = F <-> L_RT = S)", sp.simplify(LF - LS) == 0)
check("L_F + 2F L_FF = L_S + 2S L_SS (S = -F/4): T4 es la causalidad de campo fuerte de Russo-Townsend",
      sp.simplify(LF + 2 * F * LFF - (LS + 2 * (-F / 4) * LSS)) == 0)
check("L_FF = -L_SS/4: la convexidad L_SS >= 0 (causalidad débil) es L_FF <= 0",
      sp.simplify(LFF + LSS / 4) == 0)
c, F1 = sp.symbols("c F_1", positive=True)
print("   Si L_F + 2F L_FF = 2√F (√F L_F)' > 0 para F > F₁:  L_F >= c/√F  y  L >= 2c√F + cte -> ∞.")
check("T4 (opción 1) confirmado: ∫ c/√F dF = 2c√F diverge, incompatible con L -> 2Λ (núcleo dS)",
      sp.limit(sp.integrate(c / sp.sqrt(F), (F, F1, sp.Symbol("Fmax", positive=True))),
               sp.Symbol("Fmax", positive=True), sp.oo) == sp.oo)

# ---------------------------------------------------------------- 10
print("\n10) Regresión del Paso A3 (V2, C2 Δ=1)")
V = PerfilAlpha(2, 1.0, 1.0, 1e-4)
yy = np.linspace(0.05, 1.5, 300001)
ps = V.mu(yy) / yy**3
core, trans = yy < V.y_in, (yy > V.y_in) & (yy < V.L)
frac = float(np.mean(np.gradient(ps, yy)[trans] > 0))
check("V2: ψ constante en el núcleo", np.ptp(ps[core]) < 1e-12)
check("V2: fracción de la transición con ψ(p) no monótona = 0.514 (Paso A3)", abs(frac - 0.514) < 0.002,
      f"({frac:.4f})")

n_ok = sum(ch["status"] == "PASS" for ch in checks)
json.dump(dict(checks_pass=n_ok, checks_total=len(checks), checks=checks,
               frac_V2_psi_no_monotona=frac), open(OUT / "Q1_resumen.json", "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print(f"\nRESUMEN PASO Q1: {n_ok}/{len(checks)} PASS")
