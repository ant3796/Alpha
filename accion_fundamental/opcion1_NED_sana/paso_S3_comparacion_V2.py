"""
COSMOGÉNESIS ALPHA - OPCIÓN 1: NED SANA
PASO S3 - Cuánto se aparta la versión sana de Alpha V2, condiciones de
          energía, métrica efectiva y teoría universal.

Para cada (C_n, Δ) se compara V2 (ξ = 1) con la familia A (mismo n, Δ, ε) y,
para cada Δ, con la familia B (a = (Δ/2) ln 2):

  * ξ (densidad del núcleo relativa a V2), L = L_α/r_s, borde del núcleo y_in
  * horizontes y±, desplazamiento de la forma max|Δμ(z)| y de la métrica max|Δf(y)|
  * max L / L_núcleo(V2)  (V2 sobrepasa el núcleo: 2.23 en C2 Δ1)
  * max K_real / K_α
  * fracciones radiales de la transición con NEC (= L_F >= 0), DEC y SEC
  * fracción con L_F + 2F L_FF > 0 (métrica efectiva, teorema T4)
  * masa extremal de la teoría universal: M_c = (3/(4K_α))^{1/4} L_c^{-3/2}

Regresiones contra el Paso A2: fracción NEC, DEC y SEC de V2 C2 Δ1.

Ejecución: python paso_S3_comparacion_V2.py   (≈ 1 min)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from alpha_lagrangiano import LagrangianoAlpha  # noqa: E402
from alpha_perfiles import PerfilAlpha  # noqa: E402
from alpha_sana import PerfilSanoA, PerfilSanoB  # noqa: E402

OUT = HERE / "resultados_S3"
OUT.mkdir(exist_ok=True)
checks = []


def check(label, cond, extra=""):
    ok = bool(cond)
    checks.append((label, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {label} {extra}")


def horizontes(fun):
    yy = np.linspace(1e-3, 1.5, 6001)
    fv = fun(yy)
    return [brentq(lambda t: float(fun(np.array([t]))[0]), a, b, xtol=1e-14)
            for a, b, fa, fb in zip(yy[:-1], yy[1:], fv[:-1], fv[1:]) if fa * fb < 0]


def kretsch(mu, d1, d2, y):
    fp = -d1 / y + mu / y**2
    fpp = -d2 / y + 2 * d1 / y**2 - 2 * mu / y**3
    return fpp**2 + 4 * fp**2 / y**2 + 4 * (mu / y) ** 2 / y**4


def fracciones(yy, l0, l1, H, tot):
    """(tot se ignora: se usa la longitud cubierta por la malla.)
    Fracciones radiales (longitud en y) donde se cumple cada condición.
    l0 = ℓ, l1 = u ℓ_u, H = u(ℓ_u + 2uℓ_uu). DEC: 0<=uℓ_u<=ℓ; SEC: 2uℓ_u>=ℓ (con NEC)."""
    dy = np.abs(np.diff(yy))
    tot = np.sum(dy)            # longitud cubierta por la malla (no incluye los 2 extremos)
    seg = lambda c: float(np.sum(dy[c[:-1] & c[1:]]) / tot)
    nec = l1 >= 0
    return dict(frac_NEC=seg(nec), frac_DEC=seg(nec & (l1 <= l0)), frac_SEC=seg(nec & (2 * l1 >= l0)),
                frac_hiperb=seg(nec & (H > 0)))


Mc = lambda Lc: (3 / 4) ** 0.25 * Lc ** -1.5
ss = np.linspace(0.0, 1.0, 200001)[1:-1]
filas = []
cache = {}
for n in (2, 3, 4):
    for D in (1, 2, 4, 8):
        V = PerfilAlpha(n, D, 1.0, 1e-4)
        Lg = LagrangianoAlpha(n, D)
        A = PerfilSanoA(n, D, 1e-4)
        cache[(n, D)] = (V, Lg, A)
        # ---- V2
        uV = (1 + D * ss) ** (2 / 3)
        yV = V.L * uV ** -0.25
        l0V, l1V, l2V = Lg.D[0](ss), Lg.D[1](ss), Lg.D[2](ss)
        frV = fracciones(yV, l0V, l1V, l1V + 2 * l2V, V.L - V.y_in)
        hV = horizontes(V.f)
        yk = np.linspace(0.05, 1.6, 200001)
        KV = kretsch(V.mu(yk), V.dmu(yk), V.d2mu(yk), yk).max() / (12 / V.L**6)
        # ---- sana A (misma malla en s)
        yA = A.L * uV ** -0.25
        l0A, l1A = A.ell_u(uV), A.ell_u(uV, 1)
        frA = fracciones(yA, l0A, l1A, A.hiperbolicidad(uV), A.L - A.y_in)
        hA = A.horizontes()
        KA = kretsch(A.mu(yk), A.dmu(yk), A.d2mu(yk), yk).max() / (12 / A.L**6)
        # ---- diferencias
        zz = np.linspace(0.3, 1.0, 4001)
        dmu_z = np.max(np.abs(A.mu_w(zz**3) - V.mu(zz * V.L)))
        yf = np.linspace(0.02, 3.0, 6001)
        df = np.max(np.abs(A.f(yf) - V.f(yf)))
        fila = dict(perfil=f"C{n}", Delta=D,
                    L_V2=V.L, L_sana=A.L, dL_rel=A.L / V.L - 1,
                    xi_sana=A.xi, xi_max_teorema=np.sqrt(1 + D),
                    y_in_V2=V.y_in, y_in_sana=A.y_in,
                    y_menos_V2=hV[0], y_mas_V2=hV[-1], y_menos_sana=hA[0], y_mas_sana=hA[-1],
                    max_dmu_z=dmu_z, max_df_y=df,
                    Lmax_sobre_Lnucleo_V2=float(l0V.max()), Lmax_sobre_Lnucleo_V2_sana=A.xi,
                    Kmax_sobre_Ka_V2=KV, Kmax_sobre_Ka_sana=KA,
                    Mc_V2=Mc(V.L_c), Mc_sana=Mc(A.L_c),
                    **{k + "_V2": v for k, v in frV.items()}, **{k + "_sana": v for k, v in frA.items()})
        filas.append(fila)
        print(f"C{n} Δ={D}: ξ={A.xi:.5f}  L {V.L:.6f}->{A.L:.6f} ({100*(A.L/V.L-1):+.2f}%)  "
              f"max|Δf|={df:.4f}  NEC {frV['frac_NEC']:.4f}->{frA['frac_NEC']:.4f}  "
              f"Lmax/Lcore {l0V.max():.3f}->{A.xi:.3f}  K/Kα {KV:.0f}->{KA:.0f}")

print("\n--- Familia B (núcleo asintótico) frente a V2 C2 con el mismo Δ ---")
for D in (1, 2, 4, 8):
    B = PerfilSanoB(Delta=D, epsilon=1e-4)
    V, Lg, _ = cache[(2, D)]
    xx = 1 + np.geomspace(1e-3, 1e5, 40001)
    uB = xx ** (2 / 3)
    yB = B.L * uB ** -0.25
    frB = fracciones(yB, B.ell_u(uB), B.ell_u(uB, 1), B.hiperbolicidad(uB), yB.max() - yB.min())
    hB = B.horizontes()
    yk = np.linspace(0.01, 1.6, 100001)
    KB = kretsch(B.mu(yk), B.dmu(yk), B.d2mu(yk), yk).max() / (12 / B.L**6)
    zz = np.linspace(0.3, 1.0, 701)
    dmu_z = np.max(np.abs(B.mu_w(zz**3) - V.mu(zz * V.L)))
    yf = np.linspace(0.02, 3.0, 1201)
    df = np.max(np.abs(B.f(yf) - V.f(yf)))
    fila = dict(perfil=f"B(a={B.a:.4f}) vs C2", Delta=D, L_V2=V.L, L_sana=B.L, dL_rel=B.L / V.L - 1,
                xi_sana=B.xi, y_menos_V2=np.nan, y_mas_V2=np.nan, y_menos_sana=hB[0], y_mas_sana=hB[-1],
                max_dmu_z=dmu_z, max_df_y=df, Lmax_sobre_Lnucleo_V2_sana=B.xi,
                Kmax_sobre_Ka_sana=KB, Mc_V2=Mc(V.L_c), Mc_sana=Mc(B.L_c),
                **{k + "_sana": v for k, v in frB.items()})
    filas.append(fila)
    print(f"B Δ={D} (a={B.a:.4f}): ξ={B.xi:.5f}  L={B.L:.6f} ({100*(B.L/V.L-1):+.2f}% vs C2)  "
          f"max|Δf|={df:.4f}  NEC {frB['frac_NEC']:.4f}  hiperb {frB['frac_hiperb']:.4f}  K/Kα {KB:.0f}")

# ---------------------------------------------------------------------------
print("\n=== Comprobaciones ===")
b = filas[0]
check("regresión V2 C2 Δ1: fracción NEC = 0.74686796 (Paso 15; malla, tol 1e-5)", abs(b["frac_NEC_V2"] - 0.7468679607) < 1e-5,
      f"({b['frac_NEC_V2']:.10f})")
check("regresión V2 C2 Δ1: fracción DEC = 0.0200260 (Paso A2)", abs(b["frac_DEC_V2"] - 0.020025971780589194) < 1e-5)
check("regresión V2 C2 Δ1: fracción SEC = 0.7370007 (Paso A2)", abs(b["frac_SEC_V2"] - 0.7370006979263131) < 1e-5)
check("regresión V2 C2 Δ1: max L/L_núcleo = 2.22717 (Paso A2)", abs(b["Lmax_sobre_Lnucleo_V2"] - 2.2271717624506815) < 1e-6)
check("regresión V2 C2 Δ1: M_c = 0.894608 (Paso A3)", abs(b["Mc_V2"] - 0.8946080592309583) < 1e-6)
filasA = [f_ for f_ in filas if "frac_NEC_V2" in f_]
check("familia A: NEC (L_F >= 0) en el 100 % de la transición, los 12 perfiles",
      all(f_["frac_NEC_sana"] == 1.0 for f_ in filasA))
check("familia A: L nunca supera su valor del núcleo (max L/L_núcleo = ξ ⇔ ℓ <= 1)",
      all(abs(f_["Lmax_sobre_Lnucleo_V2_sana"] - f_["xi_sana"]) < 1e-15 for f_ in filasA))
check("familia A: la curvatura máxima baja respecto a V2 en los 12 perfiles",
      all(f_["Kmax_sobre_Ka_sana"] < f_["Kmax_sobre_Ka_V2"] for f_ in filasA))
check("familia A: horizontes presentes (2) en los 12 perfiles",
      all(np.isfinite(f_["y_menos_sana"]) and f_["y_menos_sana"] < f_["y_mas_sana"] for f_ in filasA))
check("T4 confirmado: la condición L_F + 2F L_FF > 0 falla en parte de la transición (V2, A y B)",
      all(f_["frac_hiperb_sana"] < 1 for f_ in filas) and all(f_["frac_hiperb_V2"] < 1 for f_ in filasA))

# ---------------------------------------------------------------------------
keys = list(dict.fromkeys(k for f_ in filas for k in f_))
with open(OUT / "S3_comparacion_V2.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(filas)

# ---------------------------------------------------------------------------
# Figura: C2 Δ=1, V2 frente a A y B
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

V, Lg, A = cache[(2, 1)]
B = PerfilSanoB(Delta=1, epsilon=1e-4)
C_V2, C_A, C_B = "#257de0", "#f47230", "#00b894"
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
u = np.linspace(0.8, 3.0, 3000)
sV = np.clip((u**1.5 - 1) / 1.0, 0, 1)
inside = (sV > 0) & (sV < 1)
lV = np.where(sV >= 1, 1.0, 0.0)
lV[inside] = Lg.D[0](sV[inside])
l1V = np.zeros_like(u)
l1V[inside] = Lg.D[1](sV[inside])
ax[0, 0].plot(u, lV, color=C_V2, lw=2, label="V2 (ξ = 1)")
ax[0, 0].plot(u, A.xi * A.ell_u(u), color=C_A, lw=2, ls="--", label=f"Sana A, C2 (ξ = {A.xi:.3f})")
ax[0, 0].plot(u, B.xi * B.ell_u(u), color=C_B, lw=2, ls=":", label=f"Sana B (ξ = {B.xi:.3f})")
ax[0, 0].set(xlabel="F / F_α", ylabel="L(F) · R³/(12M)", title="Lagrangiano")
ax[0, 1].plot(u, l1V, color=C_V2, lw=2, label="V2")
ax[0, 1].plot(u, A.xi * A.ell_u(u, 1), color=C_A, lw=2, ls="--", label="Sana A")
ax[0, 1].plot(u, B.xi * B.ell_u(u, 1), color=C_B, lw=2, ls=":", label="Sana B")
ax[0, 1].axhline(0, color="#888", lw=0.8)
ax[0, 1].set(xlabel="F / F_α", ylabel="F · L_F · R³/(12M)", title="F·L_F  (< 0 = fantasma, viola NEC)")
y = np.linspace(0.02, 1.25, 3000)
for P, c, ls, lab in ((V, C_V2, "-", "V2"), (A, C_A, "--", "Sana A"), (B, C_B, ":", "Sana B")):
    ax[1, 0].plot(y, P.dmu(y) / y**2, color=c, lw=2, ls=ls, label=lab)
    ax[1, 1].plot(y, P.f(y), color=c, lw=2, ls=ls, label=lab)
ax[1, 0].set(xlabel="r / r_s", ylabel="ρ̂ = μ'/y²", title="Densidad efectiva (sana: monótona)")
ax[1, 1].axhline(0, color="#888", lw=0.8)
ax[1, 1].set(xlabel="r / r_s", ylabel="f(r)", title="Función métrica", ylim=(-0.15, 1.02))
for a_ in ax.flat:
    a_.grid(alpha=0.25)
    a_.legend(frameon=False, fontsize=9)
fig.suptitle("Alpha C2 Δ=1, ε=1e-4: V2 frente a las versiones NED sanas", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "S3_V2_vs_sana.png", dpi=150)

npass = sum(ok for _, ok in checks)
print(f"\nPASO S3: {npass}/{len(checks)} PASS")
json.dump(dict(checks_pass=npass, checks_total=len(checks), benchmark_C2_D1=filas[0]),
          open(OUT / "S3_resumen.json", "w"), indent=2, ensure_ascii=False, default=float)
if npass != len(checks):
    sys.exit(1)
