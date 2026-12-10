"""
OPCIÓN 2 - PASO Q4: las tablas de V2 que dependen del interior, rehechas con el perfil
elegido (QT-Alpha, q = 4, ξ = ξ_min + 0.02).  NO modifica nada en V2/: escribe en
resultados_Q4/.

Para cada magnitud se calcula PRIMERO V2 con el mismo código y se compara con los valores
publicados en V2 (regresión), y DESPUÉS QT-Alpha. Así la diferencia V2 -> QT es la del
perfil, no la del código.

  Paso 12/16 (benchmark estructural, ε = 1e-4): L_α, bordes de la transición, horizontes,
     anchura atrapada, κ-/κ_S, κ+/κ_S, K_max r_s⁴, curvatura del centro, fracciones de
     condiciones de energía efectivas, exponentes críticos (anchura, κ-, κ+ ~ ε^{1/2}).
  Paso 17 (termodinámica estática, 10 M_sol): T, T/T_S, S/S_S, C/C_S, F = (T/T_S)(S/S_S).
  Paso 19 (K_α fijo, K0 = 9.459355499449133e-18 m^-4): M_c, M_T/M_c, T_max, x para el que el
     horizonte externo entra en el exterior exacto (x = L_c^{3/2}), K_max/K0.
  Paso 20 (esfera de fotones): si L_α < 1.5 r_s, la órbita de Schwarzschild en 1.5 r_s y
     b = 3√3/2 r_s existen exactamente; se buscan anillos de luz adicionales fuera del horizonte.

Notación: f(y) = 1 - C(z)/L con z = y/L.  V2: C = z²·ψ̂(z^-6) con ψ̂ = (1-χ)√x + χ;
QT-Alpha: ψ̂ = (1-χ)√x + χ Ψ_q(x).  Mismas definiciones que V2 (pasos 12-19).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import sympy as sp
from scipy.optimize import brentq, minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from alpha_qt import PerfilQT  # noqa: E402
from geometria_comun import FormaV2, Geometria  # noqa: E402

OUT = HERE / "resultados_Q4"
OUT.mkdir(exist_ok=True)
checks = []

HBAR, C_LUZ, G, KB, MSUN = 1.054571817e-34, 299792458.0, 6.67430e-11, 1.380649e-23, 1.98847e30
K0 = 9.459355499449133e-18      # m^-4, el del Paso 19 (C2 Δ4 de V2 -> M_c = 10 M_sol)


def check(label, ok, detail=""):
    ok = bool(ok)
    checks.append(dict(check=label, status="PASS" if ok else "FAIL", detail=str(detail)))
    print(f"[{'PASS' if ok else 'FAIL'}] {label} {detail}")


def benchmark(Gm, eps=1e-4):
    Gm.set_eps(eps)
    h = Gm.horizontes()
    ym, yp = h[0], h[-1]
    yin = Gm.L * (1 + Gm.F.Delta) ** (-1 / 6)
    yk = np.concatenate([np.geomspace(1e-3, 0.6, 2000), np.linspace(0.6, Gm.L * 1.001, 400001)])
    K = Gm.K(yk)
    i = int(np.argmax(K))
    # fracciones de condiciones de energía en la transición (malla uniforme, márgenes 1e-3 del ancho)
    w = Gm.L - yin
    yt = np.linspace(yin + 1e-3 * w, Gm.L - 1e-3 * w, 20000)
    mu = yt * (1 - Gm.f(yt))
    m1 = (1 - Gm.f(yt)) - yt * Gm.f(yt, 1)
    m2 = -2 * Gm.f(yt, 1) - yt * Gm.f(yt, 2)
    rho = m1 / yt**2
    pt = -m2 / (2 * yt)
    nec = rho + pt >= 0
    wec = nec & (rho >= 0)
    dec = (rho >= np.abs(pt)) & (rho >= 0)
    sec = nec & (2 * pt >= 0)
    return dict(eps=eps, L=Gm.L, y_in=yin, y_menos=ym, y_mas=yp, anchura=yp - ym,
                kappa_menos=abs(float(Gm.f(np.array([ym]), 1)[0])),
                kappa_mas=float(Gm.f(np.array([yp]), 1)[0]),
                Khat_max=float(K[i]), y_Kmax=float(yk[i]), Khat_centro=float(Gm.K(np.array([1e-4]))[0]),
                Khat_umbral=12 / Gm.L**6, NEC=float(nec.mean()), WEC=float(wec.mean()),
                DEC=float(dec.mean()), SEC=float(sec.mean()))


def termo(b, Msol=10.0):
    M = Msol * MSUN
    rs = 2 * G * M / C_LUZ**2
    T = HBAR * C_LUZ * b["kappa_mas"] / (4 * np.pi * KB * rs)
    TS = HBAR * C_LUZ**3 / (8 * np.pi * G * M * KB)
    return dict(T_K=T, T_sobre_TS=T / TS, S_sobre_SS=b["y_mas"] ** 2, C_sobre_CS=TS / T,
                F_primera_ley=(T / TS) * b["y_mas"] ** 2)


def secuencia_K0(Gm):
    Mc = C_LUZ**2 / (2 * G) * (12 / (K0 * Gm.L_c**6)) ** 0.25

    def T_de_x(x):
        Gm.set_eps(x**2 - 1)
        yp = Gm.horizontes()[-1]
        rs = 2 * G * x * Mc / C_LUZ**2
        return HBAR * C_LUZ * float(Gm.f(np.array([yp]), 1)[0]) / (4 * np.pi * KB * rs)

    xs = np.linspace(1.0005, 1.3, 300)
    Ts = np.array([T_de_x(x) for x in xs])
    i = int(np.argmax(Ts))
    r = minimize_scalar(lambda x: -T_de_x(x), bounds=(xs[max(i - 1, 0)], xs[i + 1]), method="bounded",
                        options={"xatol": 1e-9})
    Gm.set_eps(1e-4)
    yk = np.concatenate([np.geomspace(1e-3, 0.6, 2000), np.linspace(0.6, Gm.L * 1.001, 400001)])
    Kmax_K0 = float(Gm.K(yk).max() / (12 / Gm.L**6))
    return dict(M_c_Msol=Mc / MSUN, MT_sobre_Mc=float(r.x), T_max_K=float(-r.fun),
                x_horizonte_exterior=Gm.L_c**1.5, Kmax_sobre_K0=Kmax_K0)


def exponentes(Gm):
    eps = np.array([1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3])
    bs = [benchmark(Gm, e) for e in eps]
    out = {}
    for k in ("anchura", "kappa_menos", "kappa_mas"):
        out[k] = float(np.polyfit(np.log(eps), np.log([b[k] for b in bs]), 1)[0])
    Gm.set_eps(1e-4)
    return out


# ---------------------------------------------------------------- referencias publicadas de V2
REF12 = dict(L=1.026614035046479, y_in=0.9146091278477897, y_menos=0.9897766417199452,
             y_mas=0.9916216671680824, anchura=0.001845025448137250, kappa_menos=0.07330837265007162,
             kappa_mas=0.07121190780575344, Khat_max=32331.72277928, Khat_centro=20.50067014723,
             Khat_umbral=10.25033507362)
REF16 = {(2, 1): (.00184503, .0733084, 32331.7), (2, 2): (.00235297, .0574037, 26256.5),
         (2, 4): (.00283602, .0476010, 27699.1), (3, 4): (.00259710, .0520498, 26483.0),
         (2, 8): (.00322068, .0419117, 33548.2)}
REF17 = {(2, 1): (4.393827e-10, .0712119, .983314, 14.0426), (2, 2): (3.450570e-10, .0559243, .970848, 17.8813),
         (2, 4): (2.864554e-10, .0464266, .954194, 21.5394), (3, 4): (3.123822e-10, .0506286, .960626, 19.7517),
         (2, 8): (2.522764e-10, .0408871, .936086, 24.4576)}
REF19 = {(2, 1): (10.924060, 1.033376, 5.453669e-9, 1.040238, 3154.21),
         (2, 2): (10.564438, 1.056426, 5.495971e-9, 1.075648, 2928.53),
         (2, 4): (10.000000, 1.085505, 5.604264e-9, 1.136362, 3848.25),
         (3, 4): (9.859601, 1.077671, 5.718857e-9, 1.152543, 3893.39),
         (2, 8): (9.219429, 1.112986, 5.847391e-9, 1.232573, 6451.36)}

rel = lambda a, b: abs(a / b - 1)
filas = []
SET = [(2, 1), (2, 2), (2, 4), (3, 4), (2, 8)]          # el conjunto de los pasos 16-19
for (n, D) in SET + [(nn, DD) for nn in (2, 3, 4) for DD in (1, 2, 4, 8) if (nn, DD) not in SET]:
    for modelo in ("V2", "QT"):
        forma = FormaV2(n, D) if modelo == "V2" else PerfilQT(n, D, 4)
        Gm = Geometria(forma)
        b = benchmark(Gm)
        t = termo(b)
        s19 = secuencia_K0(Gm) if (n, D) in SET else {}
        ph = Gm.anillos_luz(b["y_mas"] + 1e-9)
        fila = dict(perfil=f"C{n}", Delta=D, modelo=modelo, xi=forma.xi, L_c=Gm.L_c, **b, **t, **s19,
                    anillos_luz_fuera=";".join(f"{v:.6f}" for v in ph))
        if (n, D) == (2, 1):
            fila.update({f"exp_{k}": v for k, v in exponentes(Gm).items()})
        filas.append(fila)
        tag = f"{modelo} C{n} Δ={D}"
        if modelo == "V2" and (n, D) == (2, 1):
            for k, v in REF12.items():
                check(f"regresión Paso 12: {k}", rel(b[k], v) < 2e-5, f"({b[k]:.10g} vs {v:.10g})")
            for k in ("NEC", "WEC", "SEC"):
                ref = dict(NEC=0.7482, WEC=0.7482, SEC=0.7383)[k]
                check(f"regresión Paso 12: fracción {k} (protocolo de muestreo propio)", abs(b[k] - ref) < 0.01,
                      f"({b[k]:.4f} vs {ref})")
        if modelo == "V2" and (n, D) in REF16:
            w, km, Km = REF16[(n, D)]
            check(f"regresión Paso 16 {tag}: anchura, κ-, K_max",
                  rel(b["anchura"], w) < 1e-4 and rel(b["kappa_menos"], km) < 1e-4 and rel(b["Khat_max"], Km) < 1e-4)
            T, TT, SS, CC = REF17[(n, D)]
            check(f"regresión Paso 17 {tag}: T, T/T_S, S/S_S, C/C_S",
                  rel(t["T_K"], T) < 1e-5 and rel(t["T_sobre_TS"], TT) < 1e-5 and rel(t["S_sobre_SS"], SS) < 1e-5
                  and rel(t["C_sobre_CS"], CC) < 1e-5)
            Mc, MT, Tm, xe, Kk = REF19[(n, D)]
            check(f"regresión Paso 19 {tag}: M_c, M_T/M_c, T_max, x_ext, K_max/K0",
                  rel(s19["M_c_Msol"], Mc) < 1e-5 and rel(s19["MT_sobre_Mc"], MT) < 1e-4 and
                  rel(s19["T_max_K"], Tm) < 1e-5 and rel(s19["x_horizonte_exterior"], xe) < 1e-5 and
                  rel(s19["Kmax_sobre_K0"], Kk) < 1e-4,
                  f"(M_c={s19['M_c_Msol']:.6f}, M_T/M_c={s19['MT_sobre_Mc']:.6f}, T_max={s19['T_max_K']:.6e})")
        if modelo == "QT":
            check(f"{tag}: dos horizontes y exterior exacto (L_α < 1.5 r_s -> esfera de fotones de Schwarzschild)",
                  len(Gm.horizontes()) == 2 and Gm.L < 1.5)
            check(f"{tag}: único anillo de luz fuera del horizonte, en y = 1.5", len(ph) == 1 and abs(ph[0] - 1.5) < 1e-9,
                  f"({fila['anillos_luz_fuera']})")
            check(f"{tag}: K(0) = 2ξ²K_α", rel(b["Khat_centro"], 2 * forma.xi**2 * b["Khat_umbral"]) < 1e-6)
        print(f"{tag}: L={b['L']:.5f} y±={b['y_menos']:.5f},{b['y_mas']:.5f} w={b['anchura']:.6f} "
              f"κ-={b['kappa_menos']:.5f} κ+={b['kappa_mas']:.5f} K̂max={b['Khat_max']:.0f} T/TS={t['T_sobre_TS']:.5f}"
              + (f" Mc={s19['M_c_Msol']:.4f} M_T/Mc={s19['MT_sobre_Mc']:.5f}" if s19 else ""))

for fl in filas:
    if fl["perfil"] == "C2" and fl["Delta"] == 1:
        check(f"{fl['modelo']} C2 Δ=1: exponentes críticos ≈ 1/2 (anchura, κ-, κ+)",
              all(abs(fl[f"exp_{k}"] - 0.5) < 0.01 for k in ("anchura", "kappa_menos", "kappa_mas")),
              f"({fl['exp_anchura']:.4f}, {fl['exp_kappa_menos']:.4f}, {fl['exp_kappa_mas']:.4f})")

claves = sorted({k for f_ in filas for k in f_}, key=lambda k: list(filas[0].keys()).index(k) if k in filas[0] else 999)
with (OUT / "Q4_tablas_V2_vs_QT.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=claves)
    w.writeheader()
    w.writerows(filas)
with (OUT / "Q4_checks.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["check", "status", "detail"])
    w.writeheader()
    w.writerows(checks)
n_ok = sum(c["status"] == "PASS" for c in checks)
json.dump(dict(checks_pass=n_ok, checks_total=len(checks), constantes=dict(hbar=HBAR, c=C_LUZ, G=G, kB=KB, Msun=MSUN, K0=K0),
               benchmark_C2_D1=[f_ for f_ in filas if f_["perfil"] == "C2" and f_["Delta"] == 1]),
          open(OUT / "Q4_resumen.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"\nRESUMEN PASO Q4: {n_ok}/{len(checks)} PASS")
