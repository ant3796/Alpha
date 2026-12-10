"""
COSMOGÉNESIS ALPHA - OPCIÓN 1: NED SANA
PASO S1 - Qué condición tiene que cumplir m(r) para que L(F) sea sana,
          y qué es posible y qué no (teoremas, con comprobación sympy).

Convenciones del Paso A1:  S = (1/16π)∫√(-g)[R - L(F)],  F = F_μν F^μν = 2q²/r⁴,
f = 1 - 2m/r,  m'(r) = r² L/4,  ρ = L/16π,  p_r = -ρ,  ρ + p_t = F L_F/8π.

T1 (condición)    L_F >= 0   <=>   ρ'(r) <= 0   <=>   μ(w) cóncava en w = (r/R)³.
                  Además L(F) = (12M/R³) dμ/dw  (la "densidad por volumen").
T2 (núcleo exacto + Schwarzschild exacto + transición x∈[1,1+Δ])
                  Una μ sana existe  <=>  1 < ξ < √(1+Δ)  (si L es continua).
                  Con ξ = 1 (V2) es IMPOSIBLE: generaliza el teorema del Paso 15.
T3 (estricto)     L_F > 0 en TODO F es incompatible con un núcleo de Sitter
                  exacto de tamaño finito y con un exterior Schwarzschild exacto.
                  Lo máximo posible es L_F >= 0, con L_F > 0 solo en la transición.
T4 (hiperbolicidad, condición adicional, NO pedida en el encargo)
                  La métrica efectiva de los fotones NED en fondo magnético es
                  g_eff^{μν} = L_F g^{μν} - 4 L_FF F^μ_α F^{αν}. Su parte angular
                  vale (L_F + 2F L_FF) g^{θθ}. Para cualquier L acotada
                  (cualquier núcleo de Sitter, también Hayward/Bardeen) la
                  condición L_F + 2F L_FF > 0 falla en algún rango de F.
Comprobación      En V2 (ξ = 1) la región con μ_ww > 0 coincide con la ventana
                  fantasma L_F < 0 del Paso A2.

Ejecución: python paso_S1_condicion_y_teoremas.py   (unos segundos)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from alpha_perfiles import PerfilAlpha  # noqa: E402

OUT = HERE / "resultados_S1"
OUT.mkdir(exist_ok=True)
checks = []


def check(label, cond):
    ok = bool(cond)
    checks.append((label, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {label}")


r, q, M, R = sp.symbols("r q M R", positive=True)
Fs, w, Dl, xi = sp.symbols("F w Delta xi", positive=True)
m = sp.Function("m")

# ---------------------------------------------------------------------------
print("\n=== T1: condición sobre m(r) ===")
# L(r) = 4 m'(r)/r², F(r) = 2q²/r⁴  ->  L_F = (dL/dr)/(dF/dr)
L_r = 4 * sp.diff(m(r), r) / r**2
F_r = 2 * q**2 / r**4
L_F = sp.simplify(sp.diff(L_r, r) / sp.diff(F_r, r))
rho = L_r / (16 * sp.pi)
# Fórmula: F L_F = -(r/4) dL/dr   ->   ρ + p_t = F L_F/8π = -(r/2) ρ'
check("F·L_F = -(r/4)·dL/dr   (L_F ∝ -dρ/dr, con factor positivo)",
      sp.simplify(F_r * L_F + r / 4 * sp.diff(L_r, r)) == 0)
check("ρ + p_t = F L_F/8π = -(r/2)·ρ'(r)",
      sp.simplify(F_r * L_F / (8 * sp.pi) + r / 2 * sp.diff(rho, r)) == 0)
# Variable w = (r/R)³:  m = M μ(w)
mu = sp.Function("mu")
m_w = M * mu((r / R) ** 3)
L_w = sp.simplify(4 * sp.diff(m_w, r) / r**2)
check("L = (12M/R³)·μ'(w)   (L es la derivada de μ respecto del volumen)",
      sp.simplify(L_w - 12 * M / R**3 * sp.Subs(sp.Derivative(mu(w), w), w, (r / R) ** 3).doit()) == 0)
LF_w = sp.simplify(sp.diff(L_w, r) / sp.diff(F_r, r))
# L_F = (dL/dw)(dw/dr)/(dF/dr) ; dw/dr > 0, dF/dr < 0  ->  signo(L_F) = -signo(μ'')
ratio = sp.simplify(LF_w / sp.Subs(sp.Derivative(mu(w), (w, 2)), w, (r / R) ** 3).doit())
check("L_F = -(positivo)·μ''(w)   ->   L_F >= 0  <=>  μ cóncava en w",
      sp.simplify(ratio + 9 * M * r**7 / (2 * q**2 * R**6)) == 0)
print(f"      L_F = -(9 M r^7 /(2 q² R^6))·μ''(w)")

# ---------------------------------------------------------------------------
print("\n=== T2: núcleo de Sitter exacto + Schwarzschild exacto ===")
# μ = ξ w (núcleo, w <= w_in), μ = 1 (exterior, w >= 1), w_in = (1+Δ)^{-1/2}.
# Si μ es cóncava, su pendiente σ = μ' baja de ξ a 0 de forma monótona, así que
#     0 <= σ <= ξ   en la transición, y   1 - ξ w_in = ∫_{w_in}^1 σ dw.
# Cotas:  0 <= 1 - ξ w_in <= ξ (1 - w_in)   ->   1 <= ξ <= 1/w_in = √(1+Δ).
# Si además L (∝ σ) es continua, σ no puede valer ξ en toda la transición ni 0
# en toda ella (saltaría en un extremo) -> desigualdades ESTRICTAS.
w_in = (1 + Dl) ** sp.Rational(-1, 2)
lo = sp.solve(sp.Eq(1 - xi * w_in, xi * (1 - w_in)), xi)[0]
hi = sp.solve(sp.Eq(1 - xi * w_in, 0), xi)[0]
check("cota inferior: ξ > 1  (igualdad = L con un salto en F = F_α)", sp.simplify(lo - 1) == 0)
check("cota superior: ξ < √(1+Δ)  (igualdad = L con un salto en el borde del núcleo)",
      sp.simplify(hi - sp.sqrt(1 + Dl)) == 0)
print("      Con ξ = 1 (V2) la única μ cóncava es la de densidad constante hasta r = R")
print("      con un salto a 0: L(F) discontinua. Por eso V2 tiene siempre L_F < 0 en algún sitio.")
# Construcción explícita que satura el rango con cualquier smoothstep: σ = ξ χ(s)
# da ξ = 1/(w_in + I),  I = ∫ χ dw ∈ (0, 1-w_in)  ->  ξ dentro del rango.
for D in (1, 2, 4, 8):
    wi = (1 + D) ** -0.5
    print(f"      Δ = {D}:  rango permitido  1 < ξ < {1/wi:.6f}")

# Salida si se quiere ξ = 1 EXACTO (densidad del núcleo de V2): la desigualdad
# ξ w_in <= 1 <= ξ w_ext solo exige que el exterior empiece en w_ext > 1, es decir,
# que la transición empiece ANTES de llegar a K_α (en K_Schw = x0·K_α con x0 < 1).
# Ejemplo numérico: ℓ = χ_2((x - x0)/Δ), Δ = 1; buscamos x0 con ξ = 1.
from scipy.integrate import quad as _quad
from scipy.optimize import brentq as _brentq
chi2 = sp.lambdify(sp.symbols("s"), sp.Integer(0) + 10 * sp.symbols("s")**3 - 15 * sp.symbols("s")**4
                   + 6 * sp.symbols("s")**5, "numpy")


def _masa(x0, D=1.0):
    ell = lambda ww: float(np.clip(chi2(np.clip((ww**-2 - x0) / D, 0, 1)), 0, 1))
    w_core, w_ext = (x0 + D) ** -0.5, x0 ** -0.5
    return w_core + _quad(ell, w_core, w_ext, epsabs=1e-14)[0]


x0 = _brentq(lambda t: _masa(t) - 1.0, 0.2, 0.999, xtol=1e-14)
print(f"      Variante ξ = 1: transición en x ∈ [{x0:.6f}, {x0 + 1:.6f}] (Δ = 1): empieza en")
print(f"      r = {x0 ** (-1/6):.6f}·R, con L_F >= 0 y K_α (x = 1) dentro de la transición.")
check("variante ξ = 1 posible si la transición empieza fuera de R (x0 < 1)", 0 < x0 < 1 and abs(_masa(x0) - 1) < 1e-12)

# ---------------------------------------------------------------------------
print("\n=== T3: L_F > 0 estricto en todo F es imposible con núcleo/exterior exactos ===")
# Núcleo de Sitter exacto en r < r_in  <=>  m = (Λ/6) r³  <=>  L = 2Λ constante en F > F_in
# -> L_F = 0 ahí.  Schwarzschild exacto en r > R  <=>  m = M  <=>  L = 0 en F < F_α -> L_F = 0.
Lam = sp.symbols("Lambda", positive=True)
L_core = sp.simplify(4 * sp.diff(Lam * r**3 / 6, r) / r**2)
check("núcleo dS exacto  ->  L = 2Λ constante  ->  L_F = 0", sp.simplify(L_core - 2 * Lam) == 0)
L_ext = sp.simplify(4 * sp.diff(M + 0 * r, r) / r**2)
check("exterior Schwarzschild exacto  ->  L = 0  ->  L_F = 0", L_ext == 0)
print("      Para L_F > 0 en todo F hace falta ρ estrictamente decreciente en todo r:")
print("      núcleo dS solo asintótico (r -> 0) y ningún tramo de vacío exacto.")
print("      La familia B consigue L_F > 0 para todo F > F_α manteniendo Schwarzschild exacto.")

# ---------------------------------------------------------------------------
print("\n=== T4: métrica efectiva (hiperbolicidad) ===")
th = sp.symbols("theta", positive=True)
f = sp.symbols("f", positive=True)
g = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(th) ** 2)
gi = g.inv()
Fdn = sp.zeros(4)
Fdn[2, 3] = q * sp.sin(th)
Fdn[3, 2] = -q * sp.sin(th)
Fup = gi * Fdn * gi
Finv = sp.simplify(sum(Fdn[a, b] * Fup[a, b] for a in range(4) for b in range(4)))
check("F = F_μν F^μν = 2q²/r⁴ para el monopolo", sp.simplify(Finv - 2 * q**2 / r**4) == 0)
FF = sp.simplify(Fup * g * Fup)          # F^{μα} g_{αβ} F^{βν} = F^μ_β F^{βν}
LF, LFF = sp.symbols("L_F L_FF")
geff = sp.simplify(LF * gi - 4 * LFF * FF)
check("g_eff^tt = L_F g^tt,  g_eff^rr = L_F g^rr",
      sp.simplify(geff[0, 0] - LF * gi[0, 0]) == 0 and sp.simplify(geff[1, 1] - LF * gi[1, 1]) == 0)
check("g_eff^θθ = (L_F + 2F L_FF) g^θθ   (igual para φφ)",
      sp.simplify(geff[2, 2] - (LF + 2 * Finv * LFF) * gi[2, 2]) == 0
      and sp.simplify(geff[3, 3] - (LF + 2 * Finv * LFF) * gi[3, 3]) == 0)
# L_F + 2F L_FF = 2√F d(√F L_F)/dF
Lf = sp.Function("L")
expr = 2 * sp.sqrt(Fs) * sp.diff(sp.sqrt(Fs) * sp.diff(Lf(Fs), Fs), Fs)
check("L_F + 2F L_FF = 2√F · d(√F L_F)/dF",
      sp.simplify(expr - (sp.diff(Lf(Fs), Fs) + 2 * Fs * sp.diff(Lf(Fs), Fs, 2))) == 0)
print("      Si L_F + 2F L_FF > 0 para todo F > F_α, entonces √F L_F >= c > 0, es decir")
print("      L_F >= c/√F y L(F) >= L(F_1) + 2c(√F - √F_1) -> ∞: no hay núcleo de Sitter.")
print("      Conclusión: con núcleo de Sitter (L acotada) esta condición falla siempre en")
print("      algún rango de campo fuerte. Afecta igual a Hayward, Bardeen, Dymnikova y V2.")
# Ejemplo de control: Hayward  L ∝ F^{3/2}/(1+F^{3/4})² en la variable adecuada
a = sp.symbols("a", positive=True)
Lh = Fs ** sp.Rational(3, 2) / (1 + a * Fs ** sp.Rational(3, 4)) ** 2
H = sp.simplify(sp.diff(Lh, Fs) + 2 * Fs * sp.diff(Lh, Fs, 2))
Hval = float(H.subs({a: 1, Fs: 100}))
check("control Hayward: L_F + 2F L_FF < 0 en campo fuerte (F = 100, a = 1)", Hval < 0)

# ---------------------------------------------------------------------------
print("\n=== Comprobación: en V2 la ventana fantasma = región donde μ no es cóncava en w ===")
ref = {(2, 1): 0.6652535166312978, (3, 2): 0.6223898825518716, (4, 8): 0.5930900167765019}
filas = []
for (n, D), s_ref in ref.items():
    p = PerfilAlpha(n, D, 1.0, 1e-4)
    z = sp.symbols("z", positive=True)
    mu_w = p._mu_t_z.subs(z, w ** sp.Rational(1, 3))
    d2 = sp.lambdify(w, sp.diff(mu_w, w, 2), "numpy")
    ww = np.linspace(p.z_in**3 * (1 + 1e-9), 1 - 1e-9, 200001)
    vals = d2(ww)
    pos = ww[vals > 0]
    # la región μ_ww > 0 está pegada al núcleo: su borde exterior, refinado con brentq
    from scipy.optimize import brentq
    i = int(np.searchsorted(ww, pos.max()))
    w_edge = brentq(d2, ww[i], ww[i + 1], xtol=1e-15)
    s_edge = (w_edge ** -2 - 1) / D
    ok = abs(s_edge - s_ref) < 1e-8 and pos.min() < p.z_in**3 * (1 + 1e-4)
    check(f"V2 C{n} Δ={D}: μ_ww > 0 exactamente en s ∈ [{s_edge:.10f}, 1]  (Paso A2: {s_ref:.10f})", ok)
    filas.append(dict(perfil=f"C{n}", Delta=D, s_borde_mu_ww=s_edge, s_borde_A2=s_ref))

# ---------------------------------------------------------------------------
npass = sum(ok for _, ok in checks)
print(f"\nPASO S1: {npass}/{len(checks)} PASS")
json.dump(dict(checks_pass=npass, checks_total=len(checks),
               condicion="L_F >= 0 <=> rho'(r) <= 0 <=> mu(w) concava, w=(r/R)^3; L = (12M/R^3) mu'(w)",
               rango_xi="1 < xi < sqrt(1+Delta)",
               V2_ventana=filas), open(OUT / "S1_resumen.json", "w"), indent=2, ensure_ascii=False)
if npass != len(checks):
    sys.exit(1)
