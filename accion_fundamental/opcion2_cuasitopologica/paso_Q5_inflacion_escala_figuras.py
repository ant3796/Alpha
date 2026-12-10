"""
OPCIÓN 2 - PASO Q5: pasos 7, 8 y 9 de V2 rehechos con QT-Alpha, y figuras.

  Paso 7 (diagnóstico de inflación de masa, C2 Δ=1, 10 M_sol): para ε de -0.005 a 0.1,
     estado causal, horizontes, κ- = |f'(r-)|/(2 r_s) [1/m], γ- = c κ- [1/s],
     γ-/γ_S = κ-/κ_S y tiempo de e-plegado 1/γ- [s].
  Paso 8 (ley de escala, C2 Δ=1): exponentes de la anchura, γ-/γ_S y |f_min| frente a ε en
     las ventanas [1e-6, 1e-3], [1e-5, 1e-2] y [1e-4, 1e-1].
  Paso 9 (universalidad): los mismos exponentes en la ventana cercana para los 12 perfiles.
  En V2 se comprueba primero contra los CSV publicados de V2/ (si están en el repositorio).

  Figuras (resultados_Q5/): leyes de escala V2 vs QT; tabla visual de los pasos 12-19;
     temperatura a K_α fijo (paso 19); potencial de fotones f/r² (paso 20).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from alpha_qt import PerfilQT  # noqa: E402
from geometria_comun import FormaV2, Geometria  # noqa: E402

OUT = HERE / "resultados_Q5"
OUT.mkdir(exist_ok=True)
V2DIR = HERE.parent.parent / "V2"
checks = []
G, C_LUZ, MSUN = 6.67430e-11, 299792458.0, 1.98847e30
RS = 2 * G * 10 * MSUN / C_LUZ**2


def check(label, ok, detail=""):
    ok = bool(ok)
    checks.append(dict(check=label, status="PASS" if ok else "FAIL", detail=str(detail)))
    print(f"[{'PASS' if ok else 'FAIL'}] {label} {detail}")


def estado(Gm, eps):
    Gm.set_eps(eps)
    yy = np.linspace(0.7 * Gm.L, min(1.3, 1.2 * Gm.L), 400001)
    i = int(np.argmin(Gm.f(yy)))
    r = minimize_scalar(lambda t: float(Gm.f(np.array([t]))[0]), bounds=(yy[max(i - 1, 0)], yy[i + 1]),
                        method="bounded", options={"xatol": 1e-15})
    fmin, ymin = float(r.fun), float(r.x)
    h = []
    if fmin < 0:     # una raíz a cada lado del mínimo (robusto aunque la región atrapada sea muy estrecha)
        from scipy.optimize import brentq
        F = lambda t: float(Gm.f(np.array([t]))[0])
        h = [brentq(F, 0.5 * Gm.L, ymin, xtol=1e-15), brentq(F, ymin, 1.6, xtol=1e-15)]
    d = dict(eps=eps, L=Gm.L, y_min=ymin, f_min=fmin, num_horizontes=len(h),
             estado="horizonless" if fmin > 0 else ("double_horizon" if len(h) == 2 else "critical"))
    if len(h) == 2:
        km = abs(float(Gm.f(np.array([h[0]]), 1)[0]))
        d.update(y_menos=h[0], y_mas=h[1], anchura=h[1] - h[0], kappa_menos_sobre_S=km,
                 kappa_menos_geom=km / (2 * RS), gamma_menos=C_LUZ * km / (2 * RS),
                 tiempo_efold_s=2 * RS / (C_LUZ * km))
    return d


def ajuste(eps, vals):
    p, c = np.polyfit(np.log(eps), np.log(vals), 1)
    return float(p)


VENT = {"cercana": np.array([1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3]),
        "media": np.array([1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2]),
        "lejana": np.array([1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1])}


def exponentes(Gm, vent):
    st = [estado(Gm, e) for e in vent]
    return dict(p_anchura=ajuste(vent, [s["anchura"] for s in st]),
                p_gamma=ajuste(vent, [s["kappa_menos_sobre_S"] for s in st]),
                p_fmin=ajuste(vent, [abs(s["f_min"]) for s in st]))


# ------------------------------------------------------------------ paso 7
print("Paso 7: diagnóstico de inflación de masa (C2 Δ=1, 10 M_sol)")
EPS7 = [-0.005, -0.002, -0.001, -0.0005, -0.0001, 0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
geo = {"V2": Geometria(FormaV2(2, 1.0)), "QT": Geometria(PerfilQT(2, 1.0, 4))}
filas7 = []
for m, Gm in geo.items():
    for e in EPS7:
        filas7.append(dict(modelo=m, **estado(Gm, e)))
ref7 = V2DIR / "paso7_mass_inflation_resultados.csv"
if ref7.exists():
    R = {round(float(r["eps"]), 6): r for r in csv.DictReader(open(ref7, encoding="utf-8-sig"))}
    # El Paso 7 usó k_crit redondeado a 26.819101 (el exacto es 26.8191005685): se corrige ε para comparar.
    KC_P7, KC = 26.819101, 26.819100568480817
    err = 0.0
    for e in EPS7:
        if e <= 0 or e >= 0.1 or round(e, 6) not in R:
            continue
        r = R[round(e, 6)]
        s_ = estado(geo["V2"], (1 + e) * KC_P7 / KC - 1)
        err = max(err, abs(s_["y_menos"] - float(r["r_minus_over_rs"])), abs(s_["y_mas"] - float(r["r_plus_over_rs"])),
                  abs(s_["kappa_menos_sobre_S"] / float(r["gamma_minus_over_schw"]) - 1))
    st_ok = all((f_["estado"] == "horizonless") == (f_["eps"] < 0) for f_ in filas7 if f_["modelo"] == "V2")
    check("regresión Paso 7 (V2): estados, r±, γ-/γ_S frente al CSV publicado", err < 2e-6 and st_ok, f"(error máx {err:.1e})")
else:
    print("   (V2/paso7 no encontrado: se omite la regresión)")
qt7 = [f_ for f_ in filas7 if f_["modelo"] == "QT"]
check("QT: sin horizontes para ε < 0 y dos horizontes para ε > 0 (misma fase causal que V2)",
      all((f_["estado"] == "horizonless") == (f_["eps"] < 0) and (f_["eps"] < 0 or f_["num_horizontes"] == 2) for f_ in qt7))
v2b = next(f_ for f_ in filas7 if f_["modelo"] == "V2" and f_["eps"] == 0.0001)
qtb = next(f_ for f_ in qt7 if f_["eps"] == 0.0001)
check("QT: γ- menor que en V2 en ε = 1e-4 (blueshift interno más lento)", qtb["gamma_menos"] < v2b["gamma_menos"],
      f"(γ-: V2 {v2b['gamma_menos']:.1f} s⁻¹, QT {qtb['gamma_menos']:.1f} s⁻¹)")

# ------------------------------------------------------------------ paso 8
print("\nPaso 8: ley de escala crítica (C2 Δ=1)")
filas8 = []
for m, Gm in geo.items():
    for nv, v in VENT.items():
        filas8.append(dict(modelo=m, ventana=nv, eps_min=v[0], eps_max=v[-1], **exponentes(Gm, v)))
        print(f"   {m} {nv}: {filas8[-1]}")
ref8 = V2DIR / "paso8_ley_escala_critica_ajustes.csv"
if ref8.exists():
    R8 = [r for r in csv.DictReader(open(ref8, encoding="utf-8-sig")) if r["eps_min"] == "1e-06"]
    ref = {r["label"]: float(r["p"]) for r in R8}
    mine = next(f_ for f_ in filas8 if f_["modelo"] == "V2" and f_["ventana"] == "cercana")
    check("regresión Paso 8 (V2, ventana cercana): exponentes anchura, γ-, |f_min|",
          abs(mine["p_anchura"] - ref["width_over_rs"]) < 2e-3 and abs(mine["p_gamma"] - ref["gamma_minus_over_schw"]) < 2e-3
          and abs(mine["p_fmin"] - ref["abs_f_min"]) < 2e-3,
          f"({mine['p_anchura']:.4f}/{ref['width_over_rs']:.4f}, {mine['p_gamma']:.4f}/{ref['gamma_minus_over_schw']:.4f}, "
          f"{mine['p_fmin']:.4f}/{ref['abs_f_min']:.4f})")
q8 = next(f_ for f_ in filas8 if f_["modelo"] == "QT" and f_["ventana"] == "cercana")
check("QT: raíz doble genérica (anchura y γ- ~ ε^½, |f_min| ~ ε)",
      abs(q8["p_anchura"] - 0.5) < 0.005 and abs(q8["p_gamma"] - 0.5) < 0.01 and abs(q8["p_fmin"] - 1) < 0.005)

# ------------------------------------------------------------------ paso 9
print("\nPaso 9: universalidad en los 12 perfiles (ventana cercana)")
filas9 = []
for n in (2, 3, 4):
    for D in (1, 2, 4, 8):
        for m in ("V2", "QT"):
            Gm = Geometria(FormaV2(n, D) if m == "V2" else PerfilQT(n, D, 4))
            filas9.append(dict(perfil=f"C{n}", Delta=D, modelo=m, **exponentes(Gm, VENT["cercana"])))
qt9 = [f_ for f_ in filas9 if f_["modelo"] == "QT"]
check("QT: exponentes universales en los 12 perfiles (|p-½| < 0.01 anchura y γ-, |p-1| < 0.005 |f_min|)",
      all(abs(f_["p_anchura"] - 0.5) < 0.01 and abs(f_["p_gamma"] - 0.5) < 0.01 and abs(f_["p_fmin"] - 1) < 0.005 for f_ in qt9),
      f"(γ-: {min(f_['p_gamma'] for f_ in qt9):.4f}-{max(f_['p_gamma'] for f_ in qt9):.4f})")
ref9 = V2DIR / "paso9_universalidad_ley_escala_ajustes.csv"
if ref9.exists():
    R9 = {(r["profile"], r["label"]): float(r["p"]) for r in csv.DictReader(open(ref9, encoding="utf-8-sig"))
          if r["fit_window"] == "close" and r["profile"].startswith("smoothstep_c")}
    ok = True
    for n, name in ((2, "smoothstep_c2_quintic"), (3, "smoothstep_c3_septic"), (4, "smoothstep_c4_nonic")):
        mine = next(f_ for f_ in filas9 if f_["modelo"] == "V2" and f_["perfil"] == f"C{n}" and f_["Delta"] == 1)
        ok &= abs(mine["p_gamma"] - R9[(name, "gamma_minus_over_schw")]) < 2e-3 and \
            abs(mine["p_anchura"] - R9[(name, "width_over_rs")]) < 2e-3
    check("regresión Paso 9 (V2 C2/C3/C4 Δ=1): exponentes anchura y γ-", ok)

# ------------------------------------------------------------------ figuras
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"V2": "#555555", "QT": "#d62728"}
    lab = {"V2": "V2 (núcleo dS exacto, ξ=1)", "QT": "QT-Alpha (q=4, ξ=ξ_min+0.02)"}
    eps = np.geomspace(1e-6, 1e-1, 31)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for m, Gm in geo.items():
        st = [estado(Gm, e) for e in eps]
        ax[0].loglog(eps, [s["anchura"] for s in st], color=col[m], label=lab[m])
        ax[1].loglog(eps, [s["kappa_menos_sobre_S"] for s in st], color=col[m], label=lab[m])
        ax[2].loglog(eps, [abs(s["f_min"]) for s in st], color=col[m], label=lab[m])
    for a, t, yl in zip(ax, ("Anchura de la región atrapada", "Gravedad superficial interna", "Profundidad del mínimo"),
                        ("(r₊ − r₋)/r_s", "|κ₋|/κ_S", "|f_min|")):
        a.set(title=t, xlabel="ε (distancia a la extremalidad)", ylabel=yl)
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=8)
    fig.suptitle("Pasos 7-9 con QT-Alpha (C2, Δ=1): misma ley de raíz cuadrada que V2")
    fig.tight_layout()
    fig.savefig(OUT / "Q5_leyes_escala.png", dpi=150)
    plt.close(fig)

    # tabla visual pasos 12-19
    Q4 = HERE / "resultados_Q4" / "Q4_tablas_V2_vs_QT.csv"
    rows = [r for r in csv.DictReader(open(Q4, encoding="utf-8"))]
    SET = [("C2", "1"), ("C2", "2"), ("C2", "4"), ("C3", "4"), ("C2", "8")]
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    xs = np.arange(len(SET))
    for j, (k, t, logy) in enumerate((("Khat_max", "Curvatura máxima K_max r_s⁴", True),
                                      ("kappa_menos", "|κ₋|/κ_S (inflación de masa)", False),
                                      ("T_sobre_TS", "T/T_S (10 M_⊙)", False),
                                      ("M_c_Msol", "M_c a K_α fijo (M_⊙)", False))):
        for i, m in enumerate(("V2", "QT")):
            v = [float(next(r[k] for r in rows if r["perfil"] == p and r["Delta"] == d and r["modelo"] == m)) for p, d in SET]
            ax[j].bar(xs + (i - 0.5) * 0.38, v, 0.38, color=col[m], label=lab[m])
        ax[j].set_xticks(xs, [f"{p} Δ{d}" for p, d in SET], fontsize=8)
        ax[j].set_title(t)
        if logy:
            ax[j].set_yscale("log")
        ax[j].grid(alpha=0.3, axis="y")
    ax[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "Q5_pasos12_19_V2_vs_QT.png", dpi=150)
    plt.close(fig)

    # paso 19: temperatura a K0 fijo, C2 Δ4
    HB, KB, K0 = 1.054571817e-34, 1.380649e-23, 9.459355499449133e-18
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for m in ("V2", "QT"):
        Gm = Geometria(FormaV2(2, 4.0) if m == "V2" else PerfilQT(2, 4.0, 4))
        Mc = C_LUZ**2 / (2 * G) * (12 / (K0 * Gm.L_c**6)) ** 0.25
        x = np.linspace(1.0005, 16.0 * MSUN / Mc, 400)
        T = []
        for xx in x:
            Gm.set_eps(xx**2 - 1)
            yp = Gm.horizontes()[-1]
            rs = 2 * G * xx * Mc / C_LUZ**2
            T.append(HB * C_LUZ * float(Gm.f(np.array([yp]), 1)[0]) / (4 * np.pi * KB * rs))
        ax[0].plot(x * Mc / MSUN, np.array(T) * 1e9, color=col[m], label=lab[m])
        Gm.set_eps(1e-4)
        y = np.linspace(0.3, 4, 3000)
        ax[1].plot(y, Gm.f(y) / y**2, color=col[m], label=lab[m])
    ax[0].set(xlabel="M (M_⊙)", ylabel="T_H (nK)", title="Paso 19: temperatura a K_α fijo (C2 Δ=4)")
    ys = np.linspace(1.0, 4, 300)
    ax[1].plot(ys, (1 - 1 / ys) / ys**2, ":", color="k", label="Schwarzschild")
    ax[1].axvline(1.5, color="k", lw=0.6, ls="--")
    ax[1].set(xlabel="r / r_s", ylabel="f/r²", title="Paso 20: potencial de fotones (C2 Δ=4)", ylim=(-0.3, 0.16))
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "Q5_pasos19_20.png", dpi=150)
    plt.close(fig)
    print("Figuras guardadas.")
except Exception as exc:  # pragma: no cover
    print("Sin figuras:", exc)

for name, data in (("Q5_paso7_inflacion_masa.csv", filas7), ("Q5_paso8_exponentes.csv", filas8),
                   ("Q5_paso9_universalidad.csv", filas9), ("Q5_checks.csv", checks)):
    keys = list(dict.fromkeys(k for d in data for k in d))
    with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(data)
n_ok = sum(c["status"] == "PASS" for c in checks)
json.dump(dict(checks_pass=n_ok, checks_total=len(checks), paso8=filas8,
               paso7_eps_1e_4=dict(V2=v2b, QT=qtb)), open(OUT / "Q5_resumen.json", "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
print(f"\nRESUMEN PASO Q5: {n_ok}/{len(checks)} PASS")
