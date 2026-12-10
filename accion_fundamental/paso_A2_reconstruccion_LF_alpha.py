"""
COSMOGÉNESIS ALPHA - BÚSQUEDA DE ACCIÓN FUNDAMENTAL
PASO A2 - Reconstrucción de la electrodinámica no lineal L(F) que genera
          EXACTAMENTE la métrica Alpha V2 como solución de

              S = (1/16π) ∫ √(-g) [ R - L(F) ] d^4x ,    F_{θφ} = q sinθ

QUÉ HACE ESTE SCRIPT
--------------------
1. Deduce con sympy una fórmula cerrada de L(F) para Alpha y la compara con
   la regla general L = 4 m'(r)/r² (Paso A1) evaluada en r = (2q²/F)^{1/4}.

   Resultado (unidades G=c=1, R = L_alpha en unidades físicas):

       x(F) = (F/F_α)^{3/2},     F_α = 2 q² / R^4,     s = (x-1)/Δ ∈ [0,1]

       L(F) = (24 M / R³) · [ (x^{3/2} - ξ x) χ'(s)/Δ  +  (ξ/2) χ(s) ]

   - F < F_α         (exterior r > R)  ->  L(F) = 0          (Schwarzschild)
   - F > F_α(1+Δ)^{2/3} (núcleo)        ->  L(F) = 12 M ξ/R³ = 2Λ  (de Sitter)

   El "activador" x = K_Schw/K_α se convierte en x = (F/F_α)^{3/2}: un
   cociente de INVARIANTES escalares. Ver discusión en el Paso A3.

2. Analiza la suavidad de L(F) en las dos uniones (límites laterales exactos
   de L, F L_F, F² L_FF, F³ L_FFF).

3. Estudia signos: ρ ∝ L,  ρ+p_t ∝ F L_F.  Como L >= 0 (se comprueba), WEC
   equivale a L_F >= 0. Además L_F < 0 es la condición estándar de
   "fantasma" (energía cinética negativa de las perturbaciones del campo).
   Se calcula la fracción radial de la transición con L_F >= 0 y se compara
   con la "WEC fraction" publicada en el Paso 15 (regresión: 12 perfiles).

4. Verificación independiente ("vuelta atrás"): con L(F) escrita SOLO como
   función de F, integra m'(r) = r² L(F(r))/4 desde r=0 y compara con M μ(r)
   de alpha_perfiles.py. Comprueba también que la masa total es M.

5. Guarda CSV, JSON y una figura en ./resultados_A2/

Ejecución:   python paso_A2_reconstruccion_LF_alpha.py
Requisitos:  numpy, scipy, sympy, matplotlib  (+ alpha_perfiles.py al lado)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import quad

from alpha_perfiles import PerfilAlpha, chi_poly, s_s
from alpha_lagrangiano import L_closed_x, LagrangianoAlpha

HERE = Path(__file__).resolve().parent
OUT = HERE / "resultados_A2"
OUT.mkdir(exist_ok=True)

checks = []


def check(label, ok, detail=""):
    ok = bool(ok)
    checks.append(dict(check=label, status="PASS" if ok else "FAIL", detail=detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {label} {detail}")


# WEC fractions del Paso 15 (tabla de paso15_optimizacion_transicion_validacion.md)
PASO15_WEC = {
    (2, 1): 0.74686796, (2, 2): 0.78464940, (2, 4): 0.82355628, (2, 8): 0.85837308,
    (3, 1): 0.71151848, (3, 2): 0.75354812, (3, 4): 0.79755179, (3, 8): 0.83740998,
    (4, 1): 0.68981658, (4, 2): 0.73428778, (4, 4): 0.78134872, (4, 8): 0.82432013,
}

# ============================================================================
# 1. Fórmula cerrada de L(F) y comprobación simbólica
# ============================================================================
r, R, M, q, F, xi, Delta = sp.symbols("r R M q F xi Delta", positive=True)
from alpha_lagrangiano import x  # mismo símbolo que en el módulo


def symbolic_check(n, Dl):
    """Compara la fórmula cerrada con 4 m'(r)/r² tras sustituir r(F)."""
    chi = chi_poly(n)
    Dl = sp.nsimplify(Dl)
    xr = (R / r) ** 6
    mu_r = 1 - chi.subs(s_s, (xr - 1) / Dl) * (1 - (r / R) ** 3)        # ξ = 1
    L_r = 4 * M * sp.diff(mu_r, r) / r**2
    # r en función de x: x = (R/r)^6  ->  r = R x^{-1/6}
    L_x = sp.simplify(L_r.subs(r, R * x ** sp.Rational(-1, 6)))
    closed = 12 * M / R**3 * L_closed_x(n, Dl)
    return sp.simplify(sp.expand(L_x - closed)) == 0


print("=" * 72)
print("1) Fórmula cerrada de L(F) frente a L = 4 m'/r²  (sympy, exacto)")
print("=" * 72)
for n in (2, 3, 4):
    for Dl in (1, 2, 4, 8):
        check(f"C{n} Δ={Dl}: fórmula cerrada == 4m'(r)/r² con r=R x^(-1/6)", symbolic_check(n, Dl))

# x en función de F: x = (R/r)^6 y F = 2q²/r^4  ->  x = (F/F_α)^{3/2}
Fa = 2 * q**2 / R**4
check("x = (R/r)^6 coincide con (F/F_α)^{3/2} usando F = 2q²/r^4",
      sp.simplify(((R / r) ** 6) - ((2 * q**2 / r**4) / Fa) ** sp.Rational(3, 2)) == 0)


# ============================================================================
# 2. Herramientas numéricas: ℓ(u) = L R³/(12 M ξ) con u = F/F_α
# ============================================================================
def smoothness_class(rows, union):
    """Clase de diferenciabilidad: mayor k tal que las derivadas 0..k son
    continuas. Solo se comprueban k=0..3, así que 'C3' significa 'al menos C3'."""
    k = -1
    for row in [r_ for r_ in rows if r_["union"] == union]:
        if abs(row["salto_num"]) < 1e-14:
            k += 1
        else:
            break
    return f"{k}" if k < 3 else ">=3"


# ============================================================================
# 3. Bucle sobre perfiles: uniones, signos, regresión con Paso 15
# ============================================================================
print()
print("=" * 72)
print("2-3) Uniones, condiciones de energía y regresión contra el Paso 15")
print("=" * 72)
summary = []
junction_rows = []
interval_rows = []
lag_cache = {}
for n in (2, 3, 4):
    for Dl in (1, 2, 4, 8):
        P = PerfilAlpha(n, Dl, 1.0, 1e-4)
        Lg = LagrangianoAlpha(n, Dl)
        lag_cache[(n, Dl)] = (P, Lg)

        # --- uniones
        jr = Lg.junctions()
        for row in jr:
            row.update(perfil=f"C{n}", Delta=Dl)
        junction_rows += jr
        k_out = smoothness_class(jr, jr[0]["union"])
        k_in = smoothness_class(jr, jr[4]["union"])

        # --- signos en la transición
        # (a) fronteras EXACTAS de la región L_F<0: raíces de h(s), con brentq
        roots = Lg.roots_h()
        edges_s = [0.0] + roots + [1.0]
        y_of_s = lambda sv: P.L * (1.0 + Dl * sv) ** (-1.0 / 6.0)
        len_pos = 0.0
        for a_, b_ in zip(edges_s, edges_s[1:]):
            mid_s = 0.5 * (a_ + b_)
            positive = Lg.h(mid_s) > 0
            seg = y_of_s(a_) - y_of_s(b_)
            if positive:
                len_pos += seg
            interval_rows.append(dict(perfil=f"C{n}", Delta=Dl, s_izq=a_, s_der=b_,
                                      u_izq=(1 + Dl * a_) ** (2 / 3), u_der=(1 + Dl * b_) ** (2 / 3),
                                      y_ext=y_of_s(a_), y_int=y_of_s(b_),
                                      L_F_signo="+" if positive else "-"))
        frac_nec = float(len_pos / (P.L - P.y_in))
        # (b) malla fina para máximos y fracciones DEC/SEC (orientativas)
        ss = np.linspace(0.0, 1.0, 200001)[1:-1]
        uu = (1.0 + Dl * ss) ** (2.0 / 3.0)
        l0 = Lg.D[0](ss)
        l1 = Lg.D[1](ss)
        l2 = Lg.D[2](ss)
        yy = P.L * uu ** (-0.25)
        dy = np.abs(np.diff(yy))
        dec = (l1 >= 0) & (l1 <= l0)
        sec = (l1 >= 0) & (2 * l1 >= l0)
        frac_dec = float(np.sum(dy[dec[:-1] & dec[1:]]) / (P.L - P.y_in))
        frac_sec = float(np.sum(dy[sec[:-1] & sec[1:]]) / (P.L - P.y_in))

        ell_max = float(np.max(l0))
        u_max = float(uu[np.argmax(l0)])
        ref = PASO15_WEC[(n, Dl)]
        row = dict(perfil=f"C{n}", Delta=Dl, L_over_rs=P.L, y_in=P.y_in,
                   u_in=Lg.u_in, clase_union_exterior=f"C{k_out}", clase_union_nucleo=f"C{k_in}",
                   L_min_transicion=float(np.min(l0)),
                   L_max_sobre_L_nucleo=ell_max, u_del_maximo=u_max,
                   y_del_maximo=P.L * u_max ** (-0.25),
                   frac_LF_pos_eq_WEC=frac_nec, WEC_paso15=ref,
                   dif_vs_paso15=frac_nec - ref,
                   frac_DEC=frac_dec, frac_SEC=frac_sec,
                   n_intervalos_LF_negativo=sum(1 for ir in interval_rows
                                                 if ir["perfil"] == f"C{n}" and ir["Delta"] == Dl
                                                 and ir["L_F_signo"] == "-"),
                   LFF_cambia_signo=bool(np.any(l2 > 0) and np.any(l2 < 0)))
        summary.append(row)
        print(f"C{n} Δ={Dl}: L≥0? {row['L_min_transicion'] >= -1e-15}  "
              f"max(L)/L_núcleo={ell_max:.4f}  fracción(L_F≥0)={frac_nec:.8f}  "
              f"Paso15={ref:.8f}  uniones: ext {row['clase_union_exterior']}, núcleo {row['clase_union_nucleo']}")
        check(f"C{n} Δ={Dl}: L(F) >= 0 en la malla de la transición (=> ρ >= 0)", row["L_min_transicion"] >= 0.0)
        check(f"C{n} Δ={Dl}: fracción L_F>=0 reproduce WEC del Paso 15 (tol 1e-7)",
              abs(frac_nec - ref) < 1e-7, f"(dif={frac_nec - ref:+.2e})")
        check(f"C{n} Δ={Dl}: existe región con L_F < 0 (fantasma / NEC violada)",
              row["n_intervalos_LF_negativo"] >= 1)
        check(f"C{n} Δ={Dl}: L supera el valor del núcleo (sobre-impulso, ligado al teorema del Paso 15)",
              ell_max > 1.0)

# Argumento analítico (válido para cualquier perfil con ξ = 1):
#   ℓ = g(s) χ'(s) + χ(s) con g = 2xs/(√x+1) >= 0, χ' = A s^n(1-s)^n >= 0 y
#   χ(s) = ∫_0^s χ' >= 0   =>   L(F) >= 0  =>  ρ >= 0 en toda la transición.
#   Por tanto en Alpha (ξ=1) la WEC falla SOLO por la NEC tangencial (L_F<0).
print("Analítico: con ξ=1, L = g χ' + χ con g, χ', χ >= 0  =>  ρ >= 0 siempre; WEC <=> L_F >= 0")

# ============================================================================
# 4. Vuelta atrás: integrar m' = r² L(F(r))/4 con L escrita solo en F
# ============================================================================
print()
print("=" * 72)
print("4) Verificación inversa: L(F) -> m(r) -> comparar con M μ(r)")
print("=" * 72)
back_rows = []
for key in ((2, 1), (2, 2), (2, 4), (3, 4)):
    P, Lg = lag_cache[key]
    # unidades r_s = 1:  M = 1/2,  R = L.  Elegimos q = 1 (q solo reetiqueta F).
    Mv, Rv, qv = 0.5, P.L, 1.0
    Fa_v = 2 * qv**2 / Rv**4
    Lcore = 12 * Mv / Rv**3

    def integrand(yv):
        Fv = 2 * qv**2 / yv**4
        return yv**2 * Lcore * Lg.ell(np.array([Fv / Fa_v]))[0] / 4.0

    grid = np.unique(np.concatenate([np.linspace(1e-6, 3 * Rv, 301), [P.y_in, Rv]]))
    grid.sort()
    m_num = np.zeros_like(grid)
    acc = 0.0
    # tramo [0, grid[0]]: núcleo, m = (Lcore/12) y^3
    acc = Lcore / 12 * grid[0] ** 3
    m_num[0] = acc
    for i in range(1, len(grid)):
        val, _ = quad(integrand, grid[i - 1], grid[i], epsabs=1e-15, epsrel=1e-13, limit=200)
        acc += val
        m_num[i] = acc
    m_ref = Mv * P.mu(grid)
    err = float(np.max(np.abs(m_num - m_ref)))
    M_total = m_num[-1]
    back_rows.append(dict(perfil=f"C{key[0]}", Delta=key[1], max_abs_err_m=err, M_total=M_total))
    print(f"C{key[0]} Δ={key[1]}: max|m_rec - M μ| = {err:.3e}   masa total = {M_total:.15f} (M = 0.5)")
    check(f"C{key[0]} Δ={key[1]}: L(F) reconstruye m(r) (error < 1e-10)", err < 1e-10)
    check(f"C{key[0]} Δ={key[1]}: masa total ∫ρ dV = M (constante de integración nula)",
          abs(M_total - 0.5) < 1e-10)

# ============================================================================
# 5. Límite de campo débil
# ============================================================================
print()
print("=" * 72)
print("5) Límite de campo débil (F -> 0)")
print("=" * 72)
P, Lg = lag_cache[(2, 1)]
u_weak = np.logspace(-8, -1e-12, 9)
vals = Lg.ell(u_weak)
print("u = F/F_α     :", " ".join(f"{v:.1e}" for v in u_weak))
print("L/L_núcleo    :", " ".join(f"{v:.1e}" for v in vals))
check("Para F < F_α, L(F) = 0 idénticamente (no hay límite de Maxwell L ≈ F)", np.all(vals == 0.0))

# ============================================================================
# 6. Guardar resultados y figura
# ============================================================================
def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


save("A2_resumen_perfiles.csv", summary)
save("A2_uniones_suavidad.csv", junction_rows)
save("A2_intervalos_signo_LF.csv", interval_rows)
save("A2_verificacion_inversa.csv", back_rows)
save("A2_checks.csv", checks)

# Muestras de L(F) del benchmark C2 Δ=1 para revisión manual
P, Lg = lag_cache[(2, 1)]
us = np.concatenate([np.linspace(0.5, 1.0, 26), np.linspace(1.0, Lg.u_in, 401)[1:-1],
                     np.linspace(Lg.u_in, 2.5, 26)])
rows = []
for uv in us:
    rows.append(dict(u_F_sobre_Fa=uv, x_activador=uv**1.5, y_r_sobre_rs=P.L * uv ** (-0.25),
                     L_sobre_Lnucleo=float(Lg.ell(np.array([uv]), 0)[0]),
                     u_dLdu=float(Lg.ell(np.array([uv]), 1)[0]),
                     u2_d2Ldu2=float(Lg.ell(np.array([uv]), 2)[0]),
                     rho_hat_desde_metrica=float(P.rho_hat(np.array([P.L * uv ** (-0.25)]))[0]),
                     rho_hat_desde_L=float(Lg.ell(np.array([uv]), 0)[0]) * 3 / P.L**3))
save("A2_muestras_L_de_F_C2_D1.csv", rows)
err_rho = max(abs(rw["rho_hat_desde_metrica"] - rw["rho_hat_desde_L"]) for rw in rows)
check("Muestras: ρ̂ de la métrica == L/2 en las 452 muestras (tol 1e-10)", err_rho < 1e-10, f"(max err {err_rho:.1e})")
save("A2_checks.csv", checks)

n_ok = sum(c["status"] == "PASS" for c in checks)
with (OUT / "A2_resumen.json").open("w", encoding="utf-8") as fh:
    json.dump(dict(checks_pass=n_ok, checks_total=len(checks),
                   formula="L(F) = (24M/R^3) [ (x^{3/2} - xi x) chi'(s)/Delta + (xi/2) chi(s) ],"
                           " x=(F/F_a)^{3/2}, s=(x-1)/Delta, F_a = 2 q^2 / R^4",
                   benchmark=summary[0]), fh, indent=2, ensure_ascii=False)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    colors = {(2, 1): "#1f4e79", (2, 2): "#2e86c1", (2, 4): "#85c1e9", (3, 4): "#c0392b"}
    for key, col in colors.items():
        P, Lg = lag_cache[key]
        uu = np.logspace(-0.3, np.log10(Lg.u_in * 1.5), 4000)
        ax[0].plot(uu, Lg.ell(uu), color=col, label=f"C{key[0]} Δ={key[1]}")
        ax[1].plot(uu, Lg.ell(uu, 1), color=col)
    ax[0].axhline(1, color="gray", ls=":", lw=1)
    ax[0].axvline(1, color="k", lw=0.6)
    ax[0].set(xscale="log", xlabel="u = F / F_α", ylabel="L(F) / L_núcleo",
              title="Lagrangiano NED reconstruido para Alpha")
    ax[0].legend()
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set(xscale="log", xlabel="u = F / F_α", ylabel="u dℓ/du  (signo de L_F)",
              title="L_F < 0  ->  fantasma / NEC violada")
    ax[1].axhspan(-1e3, 0, color="#f5b7b1", alpha=0.35, zorder=0)
    lo = min(np.min(lag_cache[k][1].ell(np.linspace(1.0001, lag_cache[k][1].u_in, 2000), 1)) for k in colors)
    hi = max(np.max(lag_cache[k][1].ell(np.linspace(1.0001, lag_cache[k][1].u_in, 2000), 1)) for k in colors)
    ax[1].set_ylim(lo * 1.1, hi * 1.1)
    ax[1].set_xlim(0.5, 6)
    P, Lg = lag_cache[(2, 1)]
    yy = np.linspace(0.05, 2.0, 2000)
    Fv = 2 / yy**4
    ax[2].plot(yy, P.rho_hat(yy), color="#1f4e79", label="ρ̂ = μ'/y² (métrica)")
    ax[2].plot(yy, Lg.ell(Fv / (2 / P.L**4)) * 3 / P.L**3, "--", color="#e67e22", label="L(F(y))/2 (acción)")
    ax[2].axvline(P.y_in, color="gray", ls=":")
    ax[2].axvline(P.L, color="gray", ls=":")
    ax[2].set(xlabel="y = r / r_s", ylabel="densidad adimensional", title="C2 Δ=1: métrica vs acción")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(OUT / "A2_L_de_F.png", dpi=150)
    print("Figura guardada:", OUT / "A2_L_de_F.png")
except Exception as exc:  # la figura es opcional
    print("No se pudo generar la figura:", exc)

print()
print(f"RESUMEN PASO A2: {n_ok}/{len(checks)} PASS")
