"""
OPCIÓN 2 - PASO Q3: comparación cuantitativa V2 / opción 1 (A, B) / opción 2 (QT-Alpha, QT-analítica).

  * Tabla para los 12 perfiles: ξ, L_α, y_in, horizontes, max|Δf| frente a V2,
    curvatura máxima, masa extremal M_c (teoría universal, K_α = 1).
  * ¿Qué métricas son solución de alguna teoría QT? (criterio exacto de Q1: ψ estrictamente
    decreciente en r). V2: no. Opción 1 A: no (núcleo exacto). Opción 1 B: SÍ -> se
    reconstruye su h(ψ) y se comprueba h' > 0 y h'' >= 0 (NEC).
  * Variante 2b (h analítica, clase BCH-Murcia): exterior casi Schwarzschild; cuánto se aparta.
  * Figura: ψ̂(p̂) (la inversa de h), h(u), f(y) y ρ̂(y) para C2 Δ = 1.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # no deja __pycache__ en las carpetas de V2 / opción 1

import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "opcion1_NED_sana"))
from alpha_qt import PerfilQT, PerfilQTAnalitico  # noqa: E402
from alpha_perfiles import PerfilAlpha  # noqa: E402
from alpha_sana import PerfilSanoA, PerfilSanoB  # noqa: E402

OUT = HERE / "resultados_Q3"
OUT.mkdir(exist_ok=True)
checks, rows = [], []


def check(label, ok, detail=""):
    ok = bool(ok)
    checks.append(dict(check=label, status="PASS" if ok else "FAIL", detail=str(detail)))
    print(f"[{'PASS' if ok else 'FAIL'}] {label} {detail}")


Y = np.concatenate([np.geomspace(1e-3, 0.6, 400), np.linspace(0.6, 1.4, 16001), np.linspace(1.4, 3, 400)])
YK = np.concatenate([np.geomspace(1e-3, 0.6, 400), np.linspace(0.6, 1.4, 40001)])


def psi_hat_de(P, y):
    """ψ̂ = ψ/ψ_α = μ L³/y³ para cualquier perfil (V2, A, B)."""
    return P.mu(y) * P.L**3 / y**3


def es_QT(P, y):
    """Criterio exacto (T-Q1): ψ estrictamente decreciente en r en todo r > 0."""
    ps = psi_hat_de(P, y)
    return bool(np.all(np.diff(ps) < 0)), float(np.mean(np.diff(ps) >= 0))


def horizontes(P):
    from scipy.optimize import brentq
    yy = np.linspace(0.3, 1.5, 120001)
    ff = P.f(yy)
    idx = np.where(np.sign(ff[:-1]) != np.sign(ff[1:]))[0]
    return [brentq(lambda t: float(P.f(np.array([t]))[0]), yy[i], yy[i + 1], xtol=1e-14) for i in idx]


def resumen(nombre, P, V, Kfun):
    hor = horizontes(P)
    K = Kfun(YK) * P.L**6 / 12.0
    return dict(modelo=nombre, xi=getattr(P, "xi", 1.0), L=P.L, y_menos=hor[0], y_mas=hor[-1],
                max_df_vs_V2=float(np.max(np.abs(P.f(Y) - V.f(Y)))), Kmax_sobre_Ka=float(K.max()),
                M_c=0.75**0.25 * P.L_c**-1.5)


for n in (2, 3, 4):
    for D in (1, 2, 4, 8):
        V = PerfilAlpha(n, D, 1.0, 1e-4)
        A = PerfilSanoA(n, D)
        Qp = PerfilQT(n, D, 4)
        yy = np.linspace(0.3, 1.4, 400001)
        V.kret = lambda y, V=V: (lambda f0, f1, f2: f2**2 + 4 * f1**2 / y**2 + 4 * (1 - f0)**2 / y**4)(
            1 - V.mu(y) / y, -V.dmu(y) / y + V.mu(y) / y**2,
            -V.d2mu(y) / y + 2 * V.dmu(y) / y**2 - 2 * V.mu(y) / y**3)
        rV = resumen("V2", V, V, V.kret)
        rA = resumen("opcion1_A", A, V, A.kretschmann)
        rQ = resumen("opcion2_QT", Qp, V, Qp.kretschmann)
        qtV, fV = es_QT(V, yy)
        qtA, fA = es_QT(A, yy)
        for r_ in (rV, rA, rQ):
            rows.append(dict(perfil=f"C{n}", Delta=D, **r_))
        print(f"C{n} Δ={D}:  ξ  V2 1 | A {A.xi:.3f} | QT {Qp.xi:.3f}    "
              f"max|Δf|  A {rA['max_df_vs_V2']:.3f} | QT {rQ['max_df_vs_V2']:.3f}    "
              f"Kmax/Kα  V2 {rV['Kmax_sobre_Ka']:.0f} | A {rA['Kmax_sobre_Ka']:.0f} | QT {rQ['Kmax_sobre_Ka']:.0f}    "
              f"y+  V2 {rV['y_mas']:.4f} | A {rA['y_mas']:.4f} | QT {rQ['y_mas']:.4f}")
        if n == 2 and D == 1:
            bench = dict(V2=rV, A=rA, QT=rQ)
        check(f"C{n} Δ={D}: V2 y opción 1 A NO son soluciones QT (ψ no estrictamente monótona)",
              (not qtV) and (not qtA), f"(fracción no estricta: V2 {fV:.3f}, A {fA:.3f})")
        check(f"C{n} Δ={D}: QT-Alpha: dψ/dr < 0 en todo r (analítico) y exterior idéntico a V2",
              np.all(Qp.psi(yy)[1] < 0) and np.max(np.abs(Qp.f(np.linspace(max(Qp.L, V.L), 30, 500))
                                                 - V.f(np.linspace(max(Qp.L, V.L), 30, 500)))) < 1e-13)

# ------------------------------------------------- familia B de la opción 1 como solución QT
print("\nFamilia B (opción 1) como solución de una teoría cuasi-topológica")
resB = []
for D in (1, 2, 4, 8):
    B = PerfilSanoB(Delta=D)
    yb = np.geomspace(0.05, 3.0, 200001)
    ps = psi_hat_de(B, yb)
    pp = (B.L / yb) ** 3
    strict = bool(np.all(np.diff(ps) < 0))
    # h(u) = p̂(u): tabla monótona; derivadas por diferencias en la variable u
    order = np.argsort(ps)
    u, hp = ps[order], pp[order]
    sel = (u > 1.0 + 1e-4) & (u < 0.98 * ps.max())
    u, hp = u[sel], hp[sel]
    d1 = np.gradient(hp, u)
    d2 = np.gradient(d1, u)
    frac_conv = float(np.mean(d2 >= -1e-6 * np.abs(d2).max()))
    xi_B = float(B.xi)
    rB = resumen("opcion1_B", B, PerfilAlpha(2, D, 1.0, 1e-4), B.kretschmann)
    resB.append(dict(Delta=D, xi=xi_B, L=B.L, psi_estrict_monotona=strict, min_hprima=float(d1.min()),
                     frac_h_convexa=frac_conv, y_menos=rB["y_menos"], y_mas=rB["y_mas"],
                     max_df_vs_V2_C2=rB["max_df_vs_V2"], Kmax_sobre_Ka=rB["Kmax_sobre_Ka"], M_c=rB["M_c"]))
    print(f"  B Δ={D}: ξ={xi_B:.4f} L={B.L:.4f} horizontes={rB['y_menos']:.4f},{rB['y_mas']:.4f} "
          f"max|Δf| vs V2 C2={rB['max_df_vs_V2']:.3f} Kmax/Kα={rB['Kmax_sobre_Ka']:.0f} Mc={rB['M_c']:.4f}")
    check(f"B Δ={D}: ψ estrictamente decreciente -> solución exacta de una teoría QT con h' > 0",
          strict and d1.min() > 0, f"(min h'={d1.min():.3f}, ξ={xi_B:.4f})")
    check(f"B Δ={D}: su h es convexa (h'' >= 0 <=> ρ' <= 0, la condición sana de la opción 1)",
          frac_conv > 0.999, f"(fracción {frac_conv:.4f})")

# ------------------------------------------------- variante 2b: h analítica
print("\nVariante 2b: h analítica (clase BCH-Murcia), sin umbral duro, C2 Δ=1")
V = PerfilAlpha(2, 1.0, 1.0, 1e-4)
an_rows = []
for q in (4, 8, 12):
    obj = lambda xi: float(np.max(np.abs(PerfilQTAnalitico(q, xi).f(Y) - V.f(Y))))
    r = minimize_scalar(obj, bounds=(1.01, 2.5), method="bounded", options={"xatol": 1e-5})
    P = PerfilQTAnalitico(q, r.x)
    hor = P.horizontes()
    yo = np.array([1.5, 2.0, 3.0])
    dext = P.f(yo) - (1 - 1 / yo)
    an_rows.append(dict(q=q, xi=P.xi, L=P.L, y_menos=hor[0], y_mas=hor[-1], max_df_vs_V2=r.fun,
                        df_y1p5=dext[0], df_y2=dext[1], df_y3=dext[2],
                        Kmax_sobre_Ka=float(np.max(P.kretschmann(YK)) / P.K_alpha)))
    print(f"  q={q}: ξ={P.xi:.4f} L={P.L:.4f} horizontes={hor[0]:.4f},{hor[-1]:.4f} "
          f"max|Δf|={r.fun:.3f}  δf(1.5 r_s)={dext[0]:.1e}  δf(2 r_s)={dext[1]:.1e}")
check("2b: exterior no exacto pero δf(2 r_s) < 1e-6 para q >= 8", all(abs(a["df_y2"]) < 1e-6 for a in an_rows if a["q"] >= 8))

# ------------------------------------------------- figura C2 Δ=1
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    V = PerfilAlpha(2, 1.0, 1.0, 1e-4)
    A = PerfilSanoA(2, 1.0)
    B = PerfilSanoB(Delta=1.0)
    Qp = PerfilQT(2, 1.0, 4)
    col = dict(V2="#555555", A="#1f77b4", B="#2ca02c", QT="#d62728")
    lab = dict(V2="V2 (ξ=1)", A=f"Opción 1 A (ξ={A.xi:.3f})", B=f"Opción 1 B (ξ={B.xi:.3f})",
               QT=f"Opción 2 QT-Alpha (ξ={Qp.xi:.3f})")
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    y = np.linspace(0.25, 1.6, 6000)
    for k, P in (("V2", V), ("A", A), ("B", B), ("QT", Qp)):
        ps, pp = psi_hat_de(P, y), (P.L / y) ** 3
        ax[0, 0].plot(pp, ps, color=col[k], label=lab[k])
        ax[1, 0].plot(y, P.f(y), color=col[k], label=lab[k])
        rho = (P.rho_hat(y) if k == "QT" else P.dmu(y) / y**2) * P.L**3 / 3
        ax[1, 1].plot(y / P.L, rho, color=col[k], label=lab[k])
    ax[0, 0].plot([0, 3], [0, 3], ":", color="k", lw=0.8, label="Schwarzschild ψ = p")
    ax[0, 0].set(xlim=(0, 3), ylim=(0, 1.5), xlabel="p̂ = 2M/(r³ψ_α) = √(K_Schw/K_α)",
                 ylabel="ψ̂ = (1-f)/(r²ψ_α)", title="ψ(p): la teoría QT exige que sea creciente")
    u = np.linspace(0.0, Qp.xi - 1e-3, 3000)
    ax[0, 1].plot(u, Qp.h(u), color=col["QT"], label="h QT-Alpha (C², q=4)")
    ax[0, 1].plot(u, u, ":", color="k", lw=0.8, label="GR: h = ψ")
    ax[0, 1].axvline(Qp.xi, color=col["QT"], ls="--", lw=0.8)
    ax[0, 1].set(ylim=(0, 4), xlabel="u = ψ/ψ_α", ylabel="ĥ(u)", title="Función característica de la teoría")
    ax[1, 0].axhline(0, color="k", lw=0.5)
    ax[1, 0].set(xlabel="r / r_s", ylabel="f(r)", ylim=(-0.25, 1), title="Métrica (C2, Δ=1)")
    ax[1, 1].set(xlabel="r / L_α", ylabel="ρ / ρ_núcleo(V2)", title="Densidad efectiva", xlim=(0.25, 1.1))
    for a in ax.flat:
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "Q3_V2_opcion1_opcion2.png", dpi=150)
    print("Figura guardada.")
except Exception as exc:  # pragma: no cover
    print("Sin figura:", exc)

for name, data in (("Q3_comparacion.csv", rows), ("Q3_familiaB_como_QT.csv", resB),
                   ("Q3_variante_analitica.csv", an_rows), ("Q3_checks.csv", checks)):
    with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
        w.writeheader()
        w.writerows(data)
n_ok = sum(c["status"] == "PASS" for c in checks)
json.dump(dict(checks_pass=n_ok, checks_total=len(checks), benchmark_C2_D1=bench,
               familiaB_como_QT=resB, variante_analitica=an_rows),
          open(OUT / "Q3_resumen.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"\nRESUMEN PASO Q3: {n_ok}/{len(checks)} PASS")
