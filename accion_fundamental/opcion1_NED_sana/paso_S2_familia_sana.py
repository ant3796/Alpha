"""
COSMOGÉNESIS ALPHA - OPCIÓN 1: NED SANA
PASO S2 - Construcción de las familias sanas y comprobaciones.

FAMILIA A (12 perfiles: C2/C3/C4 × Δ = 1, 2, 4, 8; ε = 1e-4 como en V2)
    L(F) = (12 M ξ / R³) · χ_n(s),   s = ((F/F_α)^{3/2} - 1)/Δ
    -> núcleo de Sitter exacto, Schwarzschild exacto, transición en el mismo
       intervalo de x = K_Schw/K_α que V2.
FAMILIA B (4 perfiles, a = (Δ/2) ln 2 con Δ = 1, 2, 4, 8)
    L(F) = (12 M ξ / R³) · exp(-a/(x-1)),   x = (F/F_α)^{3/2} > 1
    -> L_F > 0 para todo F > F_α, núcleo de Sitter asintótico.

Comprobaciones por perfil (PASS/FAIL):
  1. ξ dentro del rango del teorema T2 (A: 1 < ξ < √(1+Δ); B: ξ > 1)
  2. masa total: μ(1) = 1 y continuidad de μ en el borde del núcleo
  3. μ rápida (A: forma cerrada; B: tabla Gauss-Legendre) = cuadratura adaptativa
  4. verificación inversa: integrar m' = r² L(F(r))/4 desde r = 0 usando SOLO
     L escrita en función de F reproduce μ(y)
  5. L_F >= 0 en toda la malla y L_F > 0 en el interior de la transición
  6. ecuación de Einstein θθ (no usada en la construcción): -m''/r = F L_F - L/2
  7. dos horizontes (ε > 0), con f(y±) = 0
  8. clase de suavidad de L(F) en las uniones: A -> C^n exacta; B -> C^∞
Además: regresión de V2 (L del Paso 12) para asegurar que el módulo común no cambió.

Ejecución: python paso_S2_familia_sana.py   (≈ 1-2 min)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import quad

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from alpha_perfiles import chi_poly, regresion_paso12, s_s  # noqa: E402
from alpha_sana import PerfilSanoA, PerfilSanoB  # noqa: E402

OUT = HERE / "resultados_S2"
OUT.mkdir(exist_ok=True)
checks = []


def check(label, cond, extra=""):
    ok = bool(cond)
    checks.append((label, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {label} {extra}")


# ---------------------------------------------------------------------------
print("=== Regresión V2 ===")
_, ref, ok = regresion_paso12()
check("V2 C2 Δ=1: L = 1.026614035046 (Paso 12)", ok)


def comprobar(p, familia):
    D = p.Delta
    fila = dict(perfil=p.nombre, familia=familia, Delta=D, xi=p.xi, L=p.L, L_c=p.L_c)
    # 1. rango de ξ
    if familia == "A":
        check(f"{p.nombre}: 1 < ξ = {p.xi:.10f} < √(1+Δ) = {np.sqrt(1 + D):.6f}", 1 < p.xi < np.sqrt(1 + D))
        fila["xi_exacto"] = str(sp.radsimp(p.xi_exacto))
    else:
        check(f"{p.nombre}: ξ = {p.xi:.10f} > 1", p.xi > 1)
    # 2. masa y continuidad
    if familia == "A":
        mu_edge_t = 1 - p.xi * p._I(1.0)
        e_cont = abs(mu_edge_t - p.xi * p.w_in)
        check(f"{p.nombre}: continuidad de μ en el borde del núcleo", e_cont < 1e-11, f"(err {e_cont:.1e})")
    tot = p.xi * p._integral_ell(0.0, 1.0)
    check(f"{p.nombre}: masa total μ(r→∞) = 1", abs(tot - 1) < 1e-11, f"(err {abs(tot - 1):.1e})")
    # 3. forma cerrada vs cuadratura
    ww = np.linspace(0.02, 0.999, 40)
    e3 = np.max(np.abs(p.mu_w(ww) - p.mu_w_cuadratura(ww)))
    metodo = "cerrada" if familia == "A" else "tabla Gauss-Legendre"
    check(f"{p.nombre}: μ ({metodo}) = μ por cuadratura adaptativa", e3 < 1e-11, f"(err {e3:.1e})")
    # 4. verificación inversa desde L(F)
    yy = np.linspace(0.05, 1.3 * p.L, 25)
    dmu_F = lambda y: y**2 * float(p.L_de_F_normal(np.array([(p.L / y) ** 4]))[0]) / 2
    pts = [p.y_in] if familia == "A" else []
    acc, prev, errs = 0.0, 0.0, []
    for y in yy:
        inner = [t for t in pts + [p.L] if prev < t < y]
        acc += quad(dmu_F, prev, y, points=inner or None, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
        prev = y
        errs.append(abs(acc - float(p.mu(np.array([y]))[0])))
    e4 = max(errs)
    check(f"{p.nombre}: integrar m' = r²L(F)/4 desde r=0 reproduce μ(y)", e4 < 1e-10, f"(err {e4:.1e})")
    fila["err_inversa"] = e4
    # 5. L_F
    if familia == "A":
        ss = np.linspace(0, 1, 20001)
        uu = (1 + D * ss) ** (2 / 3)
        lf = p.ell_u(uu, 1)
        inner = lf[1:-1]
        check(f"{p.nombre}: L_F >= 0 en toda la transición y > 0 en su interior",
              lf.min() >= 0 and inner.min() > 0, f"(min interior {inner.min():.2e})")
        lfall = p.ell_u(np.linspace(0.2, 3 * p.u_in, 20001), 1)
        check(f"{p.nombre}: L_F >= 0 también fuera (exterior y núcleo: L_F = 0)", lfall.min() >= 0)
    else:
        xx = np.concatenate([1 + np.geomspace(2e-2 * p.a, 1e4, 20001)])
        uu = xx ** (2 / 3)
        lf = p.ell_u(uu, 1)
        check(f"{p.nombre}: L_F > 0 para todo F > F_α (malla x-1 ∈ [0.02a, 1e4])", lf.min() > 0,
              f"(min {lf.min():.2e})")
    # 6. ecuación θθ:  -μ''/(2y) = F L_F - L/2   (r_s = 1, m = μ/2)
    if familia == "A":
        yv = np.linspace(p.y_in * 1.0001, p.L * 0.9999, 400)
    else:
        yv = np.linspace(0.05, p.L * 0.9999, 400)
    u = (p.L / yv) ** 4
    lhs = -p.d2mu(yv) / (2 * yv)
    Lval = 6 * p.xi * p.ell_u(u) / p.L**3
    FLF = 6 * p.xi * p.ell_u(u, 1) / p.L**3
    rhs = FLF - Lval / 2
    e6 = np.max(np.abs(lhs - rhs)) / np.max(np.abs(rhs))
    check(f"{p.nombre}: ecuación de Einstein θθ (-m''/r = F L_F - L/2)", e6 < 1e-10, f"(err rel {e6:.1e})")
    # 7. horizontes
    h = p.horizontes()
    fh = [abs(float(p.f(np.array([t]))[0])) for t in h]
    check(f"{p.nombre}: dos horizontes y± = {[round(t, 8) for t in h]}", len(h) == 2 and max(fh) < 1e-12)
    fila.update(y_menos=h[0] if h else np.nan, y_mas=h[-1] if h else np.nan)
    return fila


# ---------------------------------------------------------------------------
filas = []
print("\n=== Familia A (núcleo de Sitter exacto) ===")
perfiles_A = {}
for n in (2, 3, 4):
    for D in (1, 2, 4, 8):
        p = PerfilSanoA(n, D, 1e-4)
        perfiles_A[(n, D)] = p
        fila = comprobar(p, "A")
        fila["y_in"] = p.y_in
        filas.append(fila)

print("\n=== Familia A: clase de suavidad de L(F) en las uniones ===")
# u ↔ s es un difeomorfismo C^∞ en las uniones, así que la clase en F es la de χ_n en s.
for n in (2, 3, 4):
    chi = chi_poly(n)
    d0 = [sp.diff(chi, s_s, k).subs(s_s, 0) for k in range(n + 2)]
    d1 = [sp.diff(chi, s_s, k).subs(s_s, 1) for k in range(n + 2)]
    ok = all(v == 0 for v in d0[: n + 1]) and d0[n + 1] != 0 \
        and d1[0] == 1 and all(v == 0 for v in d1[1: n + 1]) and d1[n + 1] != 0
    check(f"C{n}: L(F) es exactamente C^{n} en F = F_α y en el borde del núcleo "
          f"(salta la derivada {n + 1}: {d0[n + 1]} y {d1[n + 1]} en s)", ok)
print("      (V2: C2 era solo C¹ en el borde del núcleo; aquí C2 da L ∈ C².)")

print("\n=== Familia B (L_F > 0 en todo F > F_α) ===")
perfiles_B = {}
for D in (1, 2, 4, 8):
    p = PerfilSanoB(Delta=D, epsilon=1e-4)
    perfiles_B[D] = p
    fila = comprobar(p, "B")
    fila["a"] = p.a
    filas.append(fila)
# C^∞ en F = F_α:  todas las derivadas de exp(-a/t) -> 0 cuando t -> 0+
tt, aa = sp.symbols("t a", positive=True)
okB = all(sp.limit(sp.diff(sp.exp(-aa / tt), tt, k), tt, 0, "+") == 0 for k in range(6))
check("Familia B: L(F) es C^∞ en F = F_α (derivadas 0..5 -> 0)", okB)
# Comportamiento del núcleo: ℓ = 1 - a/x + O(x^-2), x = (R/r)^6  ->  ρ = ρ0 (1 - a (r/R)^6 + ...)
xx = sp.symbols("x", positive=True)
ser = sp.series(sp.exp(-aa / (xx - 1)), xx, sp.oo, 3).removeO()
check("Familia B: ℓ = 1 - a/x + O(1/x²)  ->  ρ = ρ0[1 - a(r/R)^6 + ...] (dS asintótico)",
      sp.simplify(sp.limit((ser - 1) * xx, xx, sp.oo) + aa) == 0)

# ---------------------------------------------------------------------------
keys = sorted({k for f_ in filas for k in f_})
with open(OUT / "S2_perfiles.csv", "w", newline="", encoding="utf-8") as fh:
    wtr = csv.DictWriter(fh, fieldnames=keys)
    wtr.writeheader()
    wtr.writerows(filas)
with open(OUT / "S2_checks.csv", "w", newline="", encoding="utf-8") as fh:
    wtr = csv.writer(fh)
    wtr.writerow(["check", "resultado"])
    for lab, ok in checks:
        wtr.writerow([lab, "PASS" if ok else "FAIL"])
npass = sum(ok for _, ok in checks)
print(f"\nPASO S2: {npass}/{len(checks)} PASS")
json.dump(dict(checks_pass=npass, checks_total=len(checks),
               formula_A="L(F) = (12 M xi / R^3) chi_n(s), s = ((F/F_a)^{3/2}-1)/Delta, xi = 1/(w_in + I), w_in=(1+Delta)^-1/2",
               formula_B="L(F) = (12 M xi / R^3) exp(-a/(x-1)), x=(F/F_a)^{3/2}",
               benchmark_A_C2_D1={k: v for k, v in filas[0].items()}),
          open(OUT / "S2_resumen.json", "w"), indent=2, ensure_ascii=False, default=float)
if npass != len(checks):
    sys.exit(1)
