"""
COSMOGÉNESIS ALPHA - BÚSQUEDA DE ACCIÓN FUNDAMENTAL
PASO A3 - El problema de covariancia del activador K_α y cómo lo resuelve
          (o no) cada ruta.

PREGUNTA
--------
Alpha activa la regularización cuando la curvatura de SCHWARZSCHILD
K_Schw(r) = 48 M²/r^6 supera K_α. Pero K_Schw no es la curvatura de la
métrica Alpha: es la curvatura que "habría" sin regularizar. Una acción
covariante solo puede depender de escalares construidos con los campos
que realmente existen. ¿Cómo se escribe x = K_Schw/K_α de forma covariante?

PARTES
------
1. Curvatura geométrica real: K_real(r) de la métrica Alpha NO es monótona
   (constante en el núcleo, pico enorme en la transición). Por tanto x NO
   puede escribirse como función de K_real: un mismo K_real corresponde a
   varios radios. => una teoría f(Kretschmann) local "directa" no reproduce
   el activador. (Comprobación numérica, perfil C2 Δ=1.)

2. En NED sí: F = F_{μν}F^{μν} = 2q²/r^4 es un INVARIANTE escalar monótono
   en r, y x = (F/F_α)^{3/2} exactamente. El activador pasa a ser un umbral
   del campo, perfectamente covariante.

3. ¿Una sola teoría para todas las masas? Si K_α es una constante universal
   (la familia "de curvatura de disparo fija" del Paso 19), la normalización
   de L es sqrt(3 K_α) y M desaparece del Lagrangiano. Queda F_α como
   segunda constante universal. Entonces UNA misma L(F) genera toda la
   familia, etiquetada por la carga q, con M ∝ q^{3/2}. Se comprueba
   numéricamente integrando las ecuaciones para varios q, y se localiza la
   carga/masa crítica a la que aparece el horizonte (extremal).

4. Comparación con gravedad cuasi-topológica (Bueno-Cano-Hennigar 2024,
   D >= 5): allí ψ = (1-f)/r² es función de p = m/r^{D-1} vía h(ψ) = p,
   con h independiente de M. Alpha tiene exactamente esa ESTRUCTURA
   (ψ depende solo de p si K_α es universal), pero se requiere que ψ(p)
   sea monótona e invertible. Se comprueba que en Alpha:
     (a) ψ es constante en todo el núcleo (h no es función), y
     (b) ψ(p) no es monótona en parte de la transición.
   => Alpha "tal cual" no es solución de una teoría cuasi-topológica;
      haría falta un núcleo asintótico y una transición monótona.

Ejecución: python paso_A3_covariancia_umbral.py   (salida en ./resultados_A3/)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq

from alpha_perfiles import PerfilAlpha
from alpha_lagrangiano import LagrangianoAlpha

HERE = Path(__file__).resolve().parent
OUT = HERE / "resultados_A3"
OUT.mkdir(exist_ok=True)
checks = []


def check(label, ok, detail=""):
    ok = bool(ok)
    checks.append(dict(check=label, status="PASS" if ok else "FAIL", detail=detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {label} {detail}")


P = PerfilAlpha(2, 1.0, 1.0, 1e-4)
Lg = LagrangianoAlpha(2, 1.0)

# ============================================================================
# 1. K_real no es monótona -> el activador no es función de la curvatura real
# ============================================================================
print("\n1) Curvatura real de la métrica Alpha frente a K_Schw (C2 Δ=1, r_s=1)")
y = np.linspace(0.3, 1.6, 200001)
mu, m1, m2 = P.mu(y), P.dmu(y), P.d2mu(y)
f = 1 - mu / y
fp = mu / y**2 - m1 / y
fpp = -2 * mu / y**3 + 2 * m1 / y**2 - m2 / y
K_real = fpp**2 + 4 * (fp / y) ** 2 + 4 * ((1 - f) / y**2) ** 2
K_schw = 12 / y**6
K_alpha = 12 / P.L**6
dK = np.diff(K_real)
n_turns = int(np.sum(np.diff(np.sign(dK[np.abs(dK) > 1e-12])) != 0))
print(f"   K_α = {K_alpha:.6f};  K_real núcleo = {K_real[0]:.6f} (= 2 K_α);  max K_real/K_α = {K_real.max() / K_alpha:.1f}")
print(f"   cambios de monotonía de K_real(y) en [0.3, 1.6]: {n_turns}")
check("K_real es constante en el núcleo (= 2 K_α)", abs(K_real[0] / K_alpha - 2) < 1e-8)
check("K_real(y) no es monótona -> x no es función univaluada de K_real", n_turns >= 1)
# Ejemplo concreto: un valor de K_real que se alcanza en varios radios
target = 0.5 * (K_real[0] + K_real.max())
crossings = y[1:][np.diff(np.sign(K_real - target)) != 0]
print(f"   K_real = {target:.2f} se alcanza en y = {np.array2string(crossings, precision=5)}")
check("Un mismo K_real corresponde a >=2 radios distintos", len(crossings) >= 2)
check("K_Schw es monótona (12/y^6), pero NO es un escalar de la métrica Alpha", np.all(np.diff(K_schw) < 0))

# ============================================================================
# 2. En NED el activador es un invariante: x = (F/F_α)^{3/2}
# ============================================================================
print("\n2) Activador como invariante del campo (sympy)")
r, M, q, Ka = sp.symbols("r M q K_alpha", positive=True)
F = 2 * q**2 / r**4
Kschw = 48 * M**2 / r**6
R = (48 * M**2 / Ka) ** sp.Rational(1, 6)       # K_Schw(R) = K_α
Fa = 2 * q**2 / R**4
check("K_Schw/K_α == (F/F_α)^{3/2} exactamente", sp.simplify(Kschw / Ka - (F / Fa) ** sp.Rational(3, 2)) == 0)
Lcore = 12 * M / R**3
check("L_núcleo = 12M/R³ = sqrt(3 K_α): M desaparece si K_α es universal",
      sp.simplify(Lcore - sp.sqrt(3 * Ka)) == 0)
print("   F_α = 2 q² (K_α/48M²)^{2/3}  ->  universal si q ∝ M^{2/3}")

# ============================================================================
# 3. Una sola L(F) universal para toda la familia de K_α fijo
# ============================================================================
print("\n3) Teoría universal: K_α = 1, F_α = 1 (unidades arbitrarias), varias cargas q")
KA, FA = 1.0, 1.0
LC = np.sqrt(3 * KA)


def L_univ(Fv):
    return LC * Lg.ell(np.atleast_1d(Fv / FA))


def solve_family(qv):
    """Integra m' = r² L(F(r))/4 con m(0)=0 (regularidad) y devuelve M, R, m(r)."""
    Rv = (2 * qv**2 / FA) ** 0.25           # radio donde F = F_α
    rin = Rv * (1 + Lg.Dl) ** (-1 / 6)
    integrand = lambda rv: rv**2 * L_univ(2 * qv**2 / rv**4)[0] / 4
    m_in = LC / 12 * rin**3                  # núcleo de Sitter exacto
    m_tr, _ = quad(integrand, rin, Rv, epsabs=1e-15, epsrel=1e-13, limit=400)
    Mv = m_in + m_tr

    def m_of_r(rv):
        if rv <= rin:
            return LC / 12 * rv**3
        if rv >= Rv:
            return Mv
        return m_in + quad(integrand, rin, rv, epsabs=1e-15, epsrel=1e-13, limit=400)[0]
    return Mv, Rv, rin, m_of_r


rows = []
qs = np.geomspace(0.3, 3.0, 13)
for qv in qs:
    Mv, Rv, rin, m_of_r = solve_family(qv)
    rs = 2 * Mv
    Ka_eff = 48 * Mv**2 / Rv**6
    # horizontes: raíces de f = 1 - 2m(r)/r
    rr = np.linspace(1e-3 * Rv, 3 * max(Rv, rs), 4000)
    fv = np.array([1 - 2 * m_of_r(t) / t for t in rr])
    n_h = int(np.sum(np.diff(np.sign(fv)) != 0))
    rows.append(dict(q=qv, M=Mv, R=Rv, R_sobre_rs=Rv / rs, K_alpha_efectiva=Ka_eff,
                     M_sobre_q32=Mv / qv**1.5, n_horizontes=n_h, f_min=float(fv.min())))
    print(f"   q={qv:7.4f}  M={Mv:.6e}  R/r_s={Rv / rs:.6f}  48M²/R^6={Ka_eff:.12f}  M/q^1.5={Mv / qv**1.5:.12f}  horizontes={n_h}")
check("Para todo q: 48M²/R^6 = K_α (la curvatura de disparo es universal)",
      all(abs(r_["K_alpha_efectiva"] - KA) < 1e-10 for r_ in rows))
check("M ∝ q^{3/2} (ley de escala de cualquier NED regular)",
      np.ptp([r_["M_sobre_q32"] for r_ in rows]) < 1e-10)

# masa crítica: R/r_s = L_c  (extremal)
Lc = P.L_c
ratio = rows[0]["M_sobre_q32"]
# R/r_s = R/(2M) con M = ratio q^{3/2}, R = (2q²)^{1/4}  ->  función de q
q_crit = brentq(lambda qv: (2 * qv**2 / FA) ** 0.25 / (2 * ratio * qv**1.5) - Lc, 1e-3, 1e3, xtol=1e-15)
M_crit = ratio * q_crit**1.5
M_crit_analitico = (3 / (4 * KA)) ** 0.25 * Lc ** (-1.5)
check("M_c = (3/(4K_α))^{1/4} L_c^{-3/2}: depende solo de K_α y de la forma del perfil",
      abs(M_crit - M_crit_analitico) < 1e-9, f"({M_crit:.10f} vs {M_crit_analitico:.10f})")
print(f"   Extremal: q_c = {q_crit:.10f},  M_c = {M_crit:.10f}  (L_c = {Lc:.12f})")
check("Masas pequeñas: sin horizonte; masas grandes: 2 horizontes (transición en M_c)",
      all((r_["n_horizontes"] == 0) == (r_["M"] < M_crit) for r_ in rows)
      and all(r_["n_horizontes"] in (0, 2) for r_ in rows))
print("   (Consistente con el Paso 19: a K_α fijo existe una masa extremal finita.)")

# ============================================================================
# 4. ¿Estructura cuasi-topológica?  ψ = 2m/r³  frente a  p = 2M/r³
# ============================================================================
print("\n4) Test de invertibilidad tipo cuasi-topológico (C2 Δ=1)")
yy = np.linspace(0.05, 1.5, 300001)
psi = P.mu(yy) / yy**3          # ψ̂ = (1-f)/y²
pp = 1 / yy**3                  # p̂ (Schwarzschild)
dpsi = np.gradient(psi, yy)
core = yy < P.y_in
trans = (yy > P.y_in) & (yy < P.L)
nonmono = trans & (dpsi > 0)     # ψ creciente con y  <=>  decreciente con p
frac_nonmono = float(np.mean(dpsi[trans] > 0))
y_nm = yy[nonmono]
print(f"   ψ en el núcleo: min={psi[core].min():.12f} max={psi[core].max():.12f} (constante)")
print(f"   Fracción de la transición con dψ/dp < 0: {frac_nonmono:.4f}  "
      f"(y ∈ [{y_nm.min():.5f}, {y_nm.max():.5f}])" if len(y_nm) else "   ψ monótona en la transición")
check("ψ constante en el núcleo -> h(ψ)=p no es una función (núcleo dS exacto a distancia finita)",
      np.ptp(psi[core]) < 1e-12)
check("ψ(p) no es monótona en parte de la transición -> h multivaluada", len(y_nm) > 0)
# relación con el sobre-impulso de densidad: dψ/dy > 0  <=>  ρ_local > ψ medio
rho_loc = P.dmu(yy) / yy**2
# dψ̂/dy = (ρ̂ - 3ψ̂)/y, y 3ψ̂ = 3μ/y³ es la densidad MEDIA dentro de y (misma normalización que ρ̂)
agree = np.mean(((rho_loc - 3 * psi) > 0)[trans] == (dpsi > 0)[trans])
check("dψ/dy > 0  <=>  densidad local > densidad media dentro de r (identidad)", agree > 0.999,
      f"(acuerdo {agree:.6f})")

# ============================================================================
with (OUT / "A3_familia_universal.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
with (OUT / "A3_checks.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["check", "status", "detail"])
    w.writeheader()
    w.writerows(checks)
n_ok = sum(c["status"] == "PASS" for c in checks)
with (OUT / "A3_resumen.json").open("w", encoding="utf-8") as fh:
    json.dump(dict(checks_pass=n_ok, checks_total=len(checks), q_crit=q_crit, M_crit=M_crit,
                   M_over_q32=ratio, unidades="K_alpha=1, F_alpha=1, G=c=1",
                   K_real_max_over_Kalpha=float(K_real.max() / K_alpha),
                   frac_transicion_psi_no_monotona=frac_nonmono), fh, indent=2, ensure_ascii=False)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].semilogy(y, K_real / K_alpha, color="#1f4e79", label="K real (métrica Alpha)")
    ax[0].semilogy(y, K_schw / K_alpha, "--", color="#e67e22", label="K Schwarzschild (activador)")
    ax[0].axhline(1, color="gray", ls=":")
    ax[0].axvspan(P.y_in, P.L, color="#d6eaf8", alpha=0.6)
    ax[0].set(xlabel="y = r/r_s", ylabel="K / K_α", title="El activador no es la curvatura real")
    ax[0].legend()
    ax[1].plot(np.log10(pp), np.log10(psi), color="#1f4e79", label="Alpha: ψ(p)")
    ax[1].plot(np.log10(pp), np.log10(pp), "--", color="gray", label="Schwarzschild: ψ = p")
    ax[1].set(xlabel="log10 p  (p = 2M/r³)", ylabel="log10 ψ  (ψ = 2m/r³)",
              title="Test cuasi-topológico: ¿ψ función invertible de p?")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "A3_covariancia.png", dpi=150)
except Exception as exc:
    print("Sin figura:", exc)

print(f"\nRESUMEN PASO A3: {n_ok}/{len(checks)} PASS")
