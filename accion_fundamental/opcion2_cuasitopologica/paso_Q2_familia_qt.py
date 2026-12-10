"""
OPCIÓN 2 - PASO Q2: la familia QT-Alpha (12 perfiles C2/C3/C4 × Δ = 1, 2, 4, 8).

  * ξ_min(n, Δ, q): menor densidad de núcleo con la que h(ψ) es función (ψ̂ monótona).
    Se tabula para q = 1, 2, 3, 4, 6 y se elige q = 4 (el que da el ξ más bajo,
    es decir lo más parecido a V2, para casi todos los perfiles).
  * Perfil de trabajo: ξ = ξ_min + 0.02 (margen para que h' esté acotada en la ventana).
  * Comprobaciones por perfil (todas numéricas o simbólicas):
     1. ξ > ξ_min > 1
     2. ψ̂(x) estrictamente creciente en una malla densa -> h es función
     3. Inversión: h(ψ̂(x)) = √x en ventana y núcleo (error máximo)
     4. Núcleo: h numérica (inversión) = forma cerrada BCH-Murcia generalizada
     5. Ecuación de campo r³ h(ψ) = 2M con ψ = (1-f)/r² leída de la métrica
     6. Exterior Schwarzschild exacto para r >= L_α
     7. Núcleo dS asintótico: ξ - ψ̂ ∝ r^{6q} (pendiente log-log) y K(0) = 2ξ²K_α
     8. Kretschmann acotado; dos horizontes; f > 0 fuera
     9. Suavidad de h: exactamente C^n (sympy: derivadas en las uniones)
    10. Masa ADM = M (desde f a radio grande)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # no deja __pycache__ en las carpetas de V2 / opción 1

import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from alpha_qt import PerfilQT, xi_minimo, _x  # noqa: E402

OUT = HERE / "resultados_Q2"
OUT.mkdir(exist_ok=True)
checks, rows = [], []
Q = 4


def check(label, ok, detail=""):
    ok = bool(ok)
    checks.append(dict(check=label, status="PASS" if ok else "FAIL", detail=str(detail)))
    if not ok:
        print(f"[FAIL] {label} {detail}")
    return ok


# --------------------------------------------------- ξ_min(q)
print("ξ_min(n, Δ, q)  (menor ξ con h(ψ) función)")
tabla_q = []
for n in (2, 3, 4):
    for D in (1, 2, 4, 8):
        row = dict(perfil=f"C{n}", Delta=D)
        for q in (1, 2, 3, 4, 6):
            row[f"xi_min_q{q}"] = xi_minimo(n, D, q)
        tabla_q.append(row)
        print(f"  C{n} Δ={D}: " + "  ".join(f"q{q}={row[f'xi_min_q{q}']:.4f}" for q in (1, 2, 3, 4, 6)))
best_q = [min((1, 2, 3, 4, 6), key=lambda q: r_[f"xi_min_q{q}"]) for r_ in tabla_q]
check("q = 4 es el óptimo o casi (ξ_min(q=4) a menos de 0.025 del mínimo en q) en los 12 perfiles",
      all(r_["xi_min_q4"] - min(r_[f"xi_min_q{q}"] for q in (1, 2, 3, 4, 6)) < 0.025 for r_ in tabla_q),
      f"q óptimos: {best_q}")

# --------------------------------------------------- perfiles
for n in (2, 3, 4):
    for D in (1, 2, 4, 8):
        P = PerfilQT(n, D, Q)
        tag = f"[C{n} Δ={D}]"
        ok = []
        ok.append(check(f"{tag} ξ > ξ_min > 1", P.xi > P.xi_min > 1, f"ξ={P.xi:.5f}"))
        xx = np.concatenate([np.linspace(1, 1 + D, 200001), np.geomspace(1 + D, 1e8, 20001)])
        d1 = P.psi_hat_x(xx, 1)
        ok.append(check(f"{tag} ψ̂(x) estrictamente creciente", np.all(d1 > 0), f"min dψ̂/dx={d1.min():.3e}"))
        xs = np.concatenate([np.linspace(1.0001, 1 + D, 300), np.geomspace(1 + D, 1e2, 100)])
        err_inv = np.max(np.abs(P.h(P.psi_hat_x(xs)) - np.sqrt(xs)) / np.sqrt(xs))
        ok.append(check(f"{tag} inversión h(ψ̂(x)) = √x", err_inv < 1e-7, f"err rel={err_inv:.1e}"))
        uc = np.linspace(P.u_borde + 1e-9, P.xi - 1e-6, 50)
        from scipy.optimize import brentq
        hnum = np.array([np.sqrt(brentq(lambda t: P.psi_hat_x(t)[0] - u, 1 + D, 1e12, xtol=1e-14, rtol=1e-15))
                         for u in uc])
        err_core = np.max(np.abs(hnum - P.h_nucleo(uc)) / P.h_nucleo(uc))
        ok.append(check(f"{tag} núcleo: h numérica = forma cerrada", err_core < 1e-9, f"err rel={err_core:.1e}"))
        y = np.linspace(0.5 * P.L, 3, 5000)   # más dentro h está mal condicionada junto al polo
        fy = P.f(y)
        psi_m = (1 - fy) / y**2
        res = np.max(np.abs(y**3 * P.psi_a * P.h(psi_m / P.psi_a) - 1.0))
        ok.append(check(f"{tag} ecuación de campo r³h(ψ) = 2M", res < 1e-7, f"max|r³h-1|={res:.1e} (r >= L_α/2)"))
        ye = np.linspace(P.L, 50, 2000)
        dext = np.max(np.abs(P.f(ye) - (1 - 1 / ye)))
        ok.append(check(f"{tag} exterior Schwarzschild exacto", dext < 1e-14, f"{dext:.1e}"))
        yc = np.geomspace(1e-3, 1e-2, 20) * P.L
        slope = np.polyfit(np.log(yc), np.log(P.deficit_nucleo((P.L / yc) ** 6)), 1)[0]
        K0 = P.kretschmann(np.array([1e-4]))[0] / P.K_alpha
        ok.append(check(f"{tag} núcleo dS asintótico: pendiente 6q = {6*Q}, K(0) = 2ξ²K_α",
                        abs(slope - 6 * Q) < 0.05 and abs(K0 / (2 * P.xi**2) - 1) < 1e-6,
                        f"pendiente={slope:.3f}, K0/K_α={K0:.5f}"))
        yk = np.concatenate([np.geomspace(1e-4, 0.5, 400), np.linspace(0.5, 2, 20001)])
        K = P.kretschmann(yk) / P.K_alpha
        hor = P.horizontes()
        fout = P.f(np.linspace(hor[-1] + 1e-6, 20, 4000)) if len(hor) == 2 else np.array([-1.0])
        ok.append(check(f"{tag} K acotado, dos horizontes, f > 0 fuera",
                        np.all(np.isfinite(K)) and len(hor) == 2 and np.all(fout > 0),
                        f"Kmax/K_α={K.max():.1f}, horizontes={[round(h_, 5) for h_ in hor]}"))
        # suavidad: derivadas en las uniones
        j1 = [sp.N(sp.diff(P.win_expr - sp.sqrt(_x), _x, j).subs(_x, 1)) for j in range(1, n + 4)]
        j2 = [sp.N(sp.diff(P.win_expr - P.Psi_expr, _x, j).subs(_x, 1 + D)) for j in range(1, n + 3)]
        c_ext = next(j for j, v in enumerate(j1, 1) if abs(v) > 1e-10) - 1
        c_core = next(j for j, v in enumerate(j2, 1) if abs(v) > 1e-10) - 1
        ok.append(check(f"{tag} h es exactamente C^{n} (umbral C^{c_ext}, borde de ventana C^{c_core})",
                        min(c_ext, c_core) == n, ""))
        yb = np.array([200.0, 400.0])
        madm = 0.5 * yb * (1 - P.f(yb))
        ok.append(check(f"{tag} masa ADM = M = 1/2", np.max(np.abs(madm - 0.5)) < 1e-12))
        # NEC efectiva (h'' >= 0 <=> ρ' <= 0) en la transición
        yt = np.linspace(P.y_in * 0.7, P.L, 40001)
        rho = P.rho_hat(yt)
        frac_nec = float(np.mean(np.gradient(rho, yt) <= 1e-12))
        rows.append(dict(perfil=f"C{n}", Delta=D, q=Q, xi_min=P.xi_min, xi=P.xi, L=P.L, y_in=P.y_in,
                         y_menos=hor[0], y_mas=hor[1], Kmax_sobre_Ka=float(K.max()), K0_sobre_Ka=K0,
                         M_c=P.M_c(), frac_NEC_ventana=frac_nec, err_inversion=err_inv,
                         err_ec_campo=res, checks_ok=sum(ok), checks=len(ok)))
        print(f"{tag} ξ_min={P.xi_min:.4f} ξ={P.xi:.4f} L={P.L:.5f} horizontes={hor[0]:.5f},{hor[1]:.5f} "
              f"Kmax/Kα={K.max():.0f} Mc={P.M_c():.4f} NEC={frac_nec:.2f}  {sum(ok)}/{len(ok)}")

for name, data in (("Q2_xi_min_por_q.csv", tabla_q), ("Q2_perfiles.csv", rows), ("Q2_checks.csv", checks)):
    with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
        w.writeheader()
        w.writerows(data)
n_ok = sum(c["status"] == "PASS" for c in checks)
json.dump(dict(checks_pass=n_ok, checks_total=len(checks), q=Q, margen_xi=0.02,
               benchmark_C2_D1=rows[0]), open(OUT / "Q2_resumen.json", "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print(f"\nRESUMEN PASO Q2: {n_ok}/{len(checks)} PASS")
