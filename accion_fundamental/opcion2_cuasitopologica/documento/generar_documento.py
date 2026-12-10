"""Genera QT_Alpha_documentacion.docx (y el PDF con LibreOffice si está instalado) a partir de
los resultados de Q1-Q5. Uso: python generar_documento.py"""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OUT = HERE / "QT_Alpha_documentacion.docx"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2.3))
sec.top_margin = sec.bottom_margin = Cm(2.2)
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(11)
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.15
for name, size in (("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)):
    h = doc.styles[name]
    h.font.name = "Calibri"
    h.font.size = Pt(size)
    h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)

# pie de página con número
p = sec.footer.paragraphs[0]
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run()
for t, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    if t:
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), t)
    else:
        el = OxmlElement("w:instrText")
        el.text = txt
    r._r.append(el)


def P(text, bold_lead=None, italic=False, size=None, align=None):
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead).bold = True
    run = p.add_run(text)
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    if align:
        p.alignment = align
    return p


def EQ(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.name = "Cambria Math"
    run.font.size = Pt(11.5)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(6)


def BUL(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


def TAB(header, rows, widths=None, size=9):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        run = c.paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(size)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            run.font.size = Pt(size)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


def FIG(path, caption, width=16):
    doc.add_picture(str(path), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = P(caption, italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
    c.paragraph_format.space_after = Pt(10)


def leer(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


Q4 = leer(BASE / "resultados_Q4" / "Q4_tablas_V2_vs_QT.csv")
Q5_9 = leer(BASE / "resultados_Q5" / "Q5_paso9_universalidad.csv")
Q5_7 = leer(BASE / "resultados_Q5" / "Q5_paso7_inflacion_masa.csv")
Q2 = leer(BASE / "resultados_Q2" / "Q2_perfiles.csv")
cuentas = {k: json.load(open(BASE / f"resultados_{k}" / f"{k}_resumen.json", encoding="utf-8"))
           for k in ("Q1", "Q2", "Q3", "Q4", "Q5")}
tot_ok = sum(c["checks_pass"] for c in cuentas.values())
tot = sum(c["checks_total"] for c in cuentas.values())


def q4(perfil, D, modelo, k):
    return float(next(r[k] for r in Q4 if r["perfil"] == perfil and r["Delta"] == str(D) and r["modelo"] == modelo))


SET = [("C2", 1), ("C2", 2), ("C2", 4), ("C3", 4), ("C2", 8)]

# ---------------------------------------------------------------- portada
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
t.paragraph_format.space_before = Pt(80)
r = t.add_run("Modelo Alpha")
r.font.size = Pt(28)
r.bold = True
r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("Realización como solución de vacío de una gravedad cuasi-topológica en cuatro dimensiones")
r.font.size = Pt(16)
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
t.paragraph_format.space_before = Pt(30)
r = t.add_run("Motivación, teoría, perfil QT-Alpha, resultados frente a V2 y limitaciones")
r.italic = True
r.font.size = Pt(12)
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
t.paragraph_format.space_before = Pt(120)
t.add_run("Antonio Rodríguez Membrive\n").bold = True
t.add_run("Documento técnico de trabajo · 10 de diciembre de 2026\n")
t.add_run(f"Código y datos: accion_fundamental/opcion2_cuasitopologica/ · {tot_ok}/{tot} comprobaciones automáticas superadas")
doc.add_page_break()

# ---------------------------------------------------------------- 0
doc.add_heading("Resumen", level=1)
P("Este documento recoge el cambio de fundamento del modelo Alpha. Hasta V2, Alpha era una geometría "
  "efectiva: se elegía el perfil de masa μ(r) y las ecuaciones de Einstein dictaban qué materia haría "
  "falta. Ahora Alpha se obtiene como solución de vacío de una teoría de gravedad: una gravedad "
  "cuasi-topológica (QT) en cuatro dimensiones, sin campos de materia.")
BUL([
    ("Qué se conserva exactamente: ", "el exterior de Schwarzschild a partir de L_α, el inicio de la regularización "
     "en K_Schw = K_α, el mismo smoothstep χ_n y la misma anchura Δ de V2, y la estructura g_tt·g_rr = −1."),
    ("Qué cambia: ", "el núcleo de Sitter pasa a ser asintótico (a 0.8 L_α la diferencia es del 0.3 %) y su densidad sube "
     "de ξ = 1 a ξ ≈ 1.27 (C2, Δ = 1). Ambos cambios son obligatorios por teorema."),
    ("Qué se gana: ", "el activador K_α se convierte en un escalar de curvatura, K_Schw = 12·h(ψ)² con ψ un autovalor "
     "del tensor de Riemann. La masa es una constante libre (teorema de Birkhoff). Desaparecen el sector de "
     "materia exótica y el problema causal de la alternativa con electrodinámica no lineal."),
    ("Resultados: ", "las tablas de V2 que dependen del interior (pasos 7, 8, 9, 12, 16, 17, 19 y 20) están "
     "recalculadas. La fenomenología es la misma: exterior y esfera de fotones de Schwarzschild, región atrapada "
     "estrecha y escalado de raíz cuadrada. La curvatura máxima baja entre 6 y 20 veces y el blueshift interno es "
     "un 18 % más lento."),
    ("Limitación principal: ", "la teoría está fijada en simetría esférica. Su comportamiento fuera de ella "
     "(perturbaciones no esféricas, hiperbolicidad) no se ha estudiado todavía en la literatura."),
])

# ---------------------------------------------------------------- 1
doc.add_heading("1. Motivación", level=1)
P("V2 dejaba tres problemas abiertos que impedían presentar Alpha como algo más que una geometría a medida:")
BUL([
    ("Sin acción. ", "La métrica no procedía de ninguna teoría; el tensor energía-momento era el que se deducía "
     "de ella, y violaba la condición de energía nula en parte de la transición."),
    ("Activador no covariante. ", "La regularización se activaba con K_Schw = 48M²/r⁶, la curvatura que tendría "
     "Schwarzschild a ese radio, que no es un escalar de la métrica Alpha. La curvatura real llega a ~3000 K_α y "
     "no es monótona, así que ninguna función de la curvatura real podía reproducir el activador."),
    ("Masa ligada a la construcción. ", "No había un principio que fijara qué familia de soluciones forma la teoría."),
])
P("Se evaluaron tres realizaciones lagrangianas (carpeta accion_fundamental/):")
TAB(["Vía", "Resultado"], [
    ["Einstein + electrodinámica no lineal (NED), pasos A1-A3 y opción 1",
     "Existe y reproduce Alpha. Con ξ > 1 se elimina el fantasma, pero toda NED con núcleo de Sitter viola la "
     "causalidad de campo fuerte (teorema T4, confirmado con Russo-Townsend). Requiere además un monopolo de un U(1) oscuro."],
    ["Campo escalar P(X, φ), paso A4", "Imposible: con g_tt·g_rr = −1 solo produce una constante cosmológica."],
    ["Gravedad cuasi-topológica, opción 2 (este documento)",
     "Existe con dos cambios mínimos y forzados. No requiere materia. Elegida."],
], widths=[6, 10.4])

# ---------------------------------------------------------------- 2
doc.add_heading("2. La gravedad cuasi-topológica", level=1)
P("Einstein usa solo el escalar de Ricci. Las teorías cuasi-topológicas añaden una torre infinita de términos de "
  "curvatura Z_n (de orden n en el tensor de Riemann), elegidos para que en simetría esférica las ecuaciones sigan "
  "siendo de segundo orden. Bueno, Cano y Hennigar (2024) mostraron que la torre completa elimina la singularidad "
  "de Schwarzschild sin añadir materia, y la construcción se ha extendido a cuatro dimensiones (Bueno, Cano, "
  "Hennigar y Murcia 2025; Borissova y Carballo-Rubio 2026):")
EQ("S = (1/16πG) ∫ d⁴x √(−g) [ R + Σₙ αₙ Zₙ ]")
P("Para métricas estáticas esféricas toda la teoría se resume en una función de una variable, h(ψ):")
EQ("ds² = −f dt² + dr²/f + r² dΩ²,     ψ ≡ (1 − f)/r² = R^{θφ}_{θφ},     r³·h(ψ) = 2GM")
BUL([
    "h(ψ) = ψ reproduce Schwarzschild; h = ψ/(1 − αψ) reproduce exactamente Hayward; h = ψ/√(1 − α²ψ²) es la "
    "solución 4D de Bueno-Cano-Hennigar-Murcia. Las tres regresiones se comprueban con sympy (paso Q1).",
    "La condición g_tt·g_rr = −1, que en V2 era una elección, la impone la propia ecuación de campo.",
    "M es la masa ADM y aparece como constante de integración. Se cumple un teorema de Birkhoff.",
    "Si h crece y diverge en un valor ψ₀, entonces f ≈ 1 − ψ₀r² cerca del centro: núcleo de Sitter.",
])
P("Borissova y Carballo-Rubio señalan explícitamente que, en su formulación no polinómica, h puede ser una función "
  "arbitraria, no necesariamente analítica. Esta libertad es la que permite el umbral exacto de Alpha (sección 3).")

# ---------------------------------------------------------------- 3
doc.add_heading("3. Qué impone la teoría sobre Alpha (teoremas)", level=1)
P("Con K_α universal, el ψ de Alpha depende de r y M solo a través de p = 2GM/r³, que es el ψ de Schwarzschild. "
  "Alpha es solución QT si y solo si la relación p ↦ ψ es invertible; h es entonces su inversa. Los teoremas "
  "siguientes, todos comprobados con sympy, dicen qué hace falta cambiar.")
doc.add_heading("T-Q1. El núcleo de Sitter solo puede ser asintótico", level=2)
EQ("ψ′(r) = −3·h(ψ) / (r·h′(ψ)) < 0")
P("ψ decrece estrictamente con r. Un núcleo de Sitter exacto (ψ constante en un intervalo) requeriría h′ = ∞ en un "
  "intervalo, y h dejaría de ser una función. V2, con ψ constante en el núcleo y no monótona en el 51 % de la "
  "transición, no es solución de ninguna teoría QT.")
doc.add_heading("T-Q2. Umbral exacto ⇔ h no analítica", level=2)
P("Que el exterior sea exactamente Schwarzschild equivale a h(ψ) = ψ para ψ ≤ ψ_α. Si h fuera analítica, el teorema "
  "de identidad obligaría a h ≡ ψ en todas partes y no habría regularización. El umbral de Alpha requiere, por tanto, "
  "la formulación no polinómica con h arbitraria.")
doc.add_heading("T-Q3. El núcleo es más denso que en V2: ξ > 1", level=2)
P("En el umbral ψ = ψ_α y ψ crece estrictamente hacia dentro, así que ψ_núcleo = ξ·ψ_α con ξ > 1 (V2 tiene ξ = 1). "
  "A diferencia de la opción NED, no hay cota superior para ξ.")
doc.add_heading("T-Q4. Densidad efectiva y jerarquía de condiciones", level=2)
EQ("ρ = 3(ψ − h/h′),     ρ′ = 3ψ′·h·h″/h′²,     ρ̄ − ρ = 3h/h′ > 0")
P("Ser solución QT equivale a h′ > 0, es decir, a que la densidad local sea menor que la media. La condición de "
  "energía nula tangencial equivale a h″ ≥ 0 (h convexa), lo que coincide con la literatura. La condición sana de la "
  "opción NED (densidad no creciente) implica la condición QT.")
doc.add_heading("T-Q5. El activador se vuelve geométrico", level=2)
EQ("K_Schw(r) = 48G²M²/r⁶ = 12·h(R^{θφ}_{θφ})²")
P("Sobre cualquier solución, la curvatura de disparo de V2 es una función local del autovalor angular del tensor de "
  "Riemann. El umbral K_Schw = K_α equivale a h(ψ) = ψ_α ≡ √(K_α/12). No hacen falta campos auxiliares ni cargas.")

# ---------------------------------------------------------------- 4
doc.add_heading("4. El perfil QT-Alpha", level=1)
P("Con x = K_Schw/K_α, s = (x − 1)/Δ recortado a [0, 1] y ψ̂ = ψ/ψ_α, el único cambio respecto a V2 está en el núcleo:")
EQ("V2:  ψ̂ = (1 − χₙ(s))·√x + χₙ(s)·1")
EQ("QT-Alpha:  ψ̂ = (1 − χₙ(s))·√x + χₙ(s)·Ψ_q(x),     Ψ_q(x) = ξ√x / (x^q + ξ^{2q} − 1)^{1/(2q)}")
P("Ψ_q vale 1 en el umbral y tiende a ξ hacia dentro. Es el núcleo de una teoría regular conocida (para q = 1, la de "
  "Bueno-Cano-Hennigar-Murcia), con función característica en forma cerrada:")
EQ("h_núcleo(u) = u·[(ξ^{2q} − 1)/(ξ^{2q} − u^{2q})]^{1/(2q)},     u = ψ/ψ_α")
P("La teoría completa es relatividad general exacta por debajo del umbral (h = ψ), la inversa de la ventana en la "
  "transición y h_núcleo dentro, con un polo en ψ = ξψ_α. Es exactamente de clase Cⁿ, como el smoothstep de V2.")
doc.add_heading("Elección de los parámetros", level=2)
P("Para valores de ξ pequeños la mezcla con χₙ vuelve a dejar ψ̂ no monótona. Existe un mínimo ξ_min(n, Δ, q). Se "
  "elige q = 4, que minimiza ξ_min (es lo más parecido a V2), y ξ = ξ_min + 0.02, para que h′ esté acotada.")
TAB(["Perfil", "ξ_min", "ξ", "L_α/r_s", "Horizontes r₋, r₊ (r_s)", "K_max/K_α", "K(0)/K_α"],
    [[f"{r['perfil']} Δ{r['Delta']}", f"{float(r['xi_min']):.4f}", f"{float(r['xi']):.4f}", f"{float(r['L']):.4f}",
      f"{float(r['y_menos']):.4f}, {float(r['y_mas']):.4f}", f"{float(r['Kmax_sobre_Ka']):.0f}", f"{float(r['K0_sobre_Ka']):.3f}"]
     for r in Q2], widths=[2, 1.8, 1.8, 2, 4, 2.2, 2])
P("Propiedades comprobadas en los 12 perfiles (paso Q2, 121/121): h es una función estrictamente creciente; la "
  "ecuación de campo r³h(ψ) = 2M se cumple con un error ≤ 10⁻⁷; el exterior es exactamente Schwarzschild; el núcleo es "
  "de Sitter asintótico con ξ − ψ̂ ∝ r²⁴ y K(0) = 2ξ²K_α; la curvatura está acotada; hay dos horizontes; la masa ADM "
  "es M; y h es exactamente Cⁿ en las dos uniones.")
FIG(BASE / "resultados_Q3" / "Q3_V2_opcion1_opcion2.png",
    "Figura 1. C2, Δ = 1. Arriba a la izquierda, ψ(p): la teoría QT exige que sea creciente; V2 (gris) no lo es. "
    "Arriba a la derecha, la función característica h de QT-Alpha. Abajo, la métrica f(r) y la densidad efectiva.")

# ---------------------------------------------------------------- 5
doc.add_page_break()
doc.add_heading("5. Resultados frente a V2", level=1)
P("Cada magnitud se calculó primero para V2 con el mismo código y se comparó con los valores publicados (pasos 7, 8, "
  "9, 12, 16, 17 y 19). Todas las regresiones se superan, con diferencias de 10⁻⁵ o menores. Después se calculó la "
  "misma magnitud para QT-Alpha. Las diferencias que se muestran se deben, por tanto, al perfil y no al código.")
doc.add_heading("5.1 Benchmark estructural (pasos 12 y 16), ε = 10⁻⁴", level=2)
rows = []
for p_, D in SET:
    for m in ("V2", "QT"):
        rows.append([f"{p_} Δ{D}", "V2" if m == "V2" else "QT-Alpha", f"{q4(p_, D, m, 'xi'):.4f}",
                     f"{q4(p_, D, m, 'L'):.5f}", f"{q4(p_, D, m, 'y_menos'):.5f}", f"{q4(p_, D, m, 'y_mas'):.5f}",
                     f"{q4(p_, D, m, 'anchura'):.5f}", f"{q4(p_, D, m, 'kappa_menos'):.4f}",
                     f"{q4(p_, D, m, 'Khat_max'):.0f}", f"{q4(p_, D, m, 'Khat_centro'):.1f}"])
TAB(["Perfil", "Modelo", "ξ", "L_α/r_s", "r₋/r_s", "r₊/r_s", "Anchura", "|κ₋|/κ_S", "K_max r_s⁴", "K(0) r_s⁴"], rows, size=8)
doc.add_heading("5.2 Termodinámica condicional (paso 17, 10 M_⊙) y secuencias a K_α fijo (paso 19)", level=2)
P("Se usan la temperatura de Killing y la entropía de área, como en V2. Para el paso 19, K0 = 9.459355499449133×10⁻¹⁸ m⁻⁴, "
  "el mismo valor que hace M_c = 10 M_⊙ para C2 Δ4 en V2.")
rows = []
for p_, D in SET:
    for m in ("V2", "QT"):
        rows.append([f"{p_} Δ{D}", "V2" if m == "V2" else "QT-Alpha", f"{q4(p_, D, m, 'T_K'):.3e}",
                     f"{q4(p_, D, m, 'T_sobre_TS'):.4f}", f"{q4(p_, D, m, 'S_sobre_SS'):.4f}",
                     f"{q4(p_, D, m, 'F_primera_ley'):.4f}", f"{q4(p_, D, m, 'M_c_Msol'):.3f}",
                     f"{q4(p_, D, m, 'MT_sobre_Mc'):.4f}", f"{q4(p_, D, m, 'T_max_K'):.3e}",
                     f"{q4(p_, D, m, 'Kmax_sobre_K0'):.0f}"])
TAB(["Perfil", "Modelo", "T (K)", "T/T_S", "S/S_S", "F", "M_c/M_⊙", "M_T/M_c", "T_max (K)", "K_max/K0"], rows, size=8)
FIG(BASE / "resultados_Q5" / "Q5_pasos12_19_V2_vs_QT.png",
    "Figura 2. Curvatura máxima, gravedad superficial interna, temperatura y masa crítica: V2 (gris) frente a QT-Alpha (rojo).", 17)
doc.add_heading("5.3 Inflación de masa y leyes de escala (pasos 7, 8 y 9)", level=2)
g = {m: next(r for r in Q5_7 if r["modelo"] == m and r["eps"] == "0.0001") for m in ("V2", "QT")}
P(f"La fase causal es la misma que en V2: sin horizontes para ε < 0 y dos horizontes para ε > 0. Para C2 Δ1, a 10 M_⊙ "
  f"y ε = 10⁻⁴, la tasa de blueshift interna es γ₋ = {float(g['QT']['gamma_menos']):.0f} s⁻¹ frente a "
  f"{float(g['V2']['gamma_menos']):.0f} s⁻¹ en V2, un 18 % más lenta. El diagnóstico sigue siendo cinemático: no "
  "resuelve la inflación de masa, que es un problema abierto común a todo agujero negro regular con horizonte interno.")
rows = []
for n in ("C2", "C3", "C4"):
    for D in ("1", "2", "4", "8"):
        r2 = {m: next(r for r in Q5_9 if r["perfil"] == n and r["Delta"] == D and r["modelo"] == m) for m in ("V2", "QT")}
        rows.append([f"{n} Δ{D}"] + [f"{float(r2[m][k]):.4f}" for m in ("V2", "QT") for k in ("p_anchura", "p_gamma", "p_fmin")])
TAB(["Perfil", "V2 anchura", "V2 γ₋", "V2 |f_min|", "QT anchura", "QT γ₋", "QT |f_min|"], rows, size=8)
P("Los exponentes (ventana ε ∈ [10⁻⁶, 10⁻³]) son los de una raíz doble genérica: 1/2 para la anchura y γ₋, 1 para "
  "|f_min|. Son universales en los 12 perfiles, igual que en V2.")
FIG(BASE / "resultados_Q5" / "Q5_leyes_escala.png", "Figura 3. Leyes de escala cerca de la extremalidad (C2, Δ = 1).", 17)
doc.add_heading("5.4 Esfera de fotones (paso 20)", level=2)
P("En todos los perfiles L_α < 1.5 r_s, así que la órbita circular de fotones en 1.5 r_s y el parámetro de impacto "
  "crítico b = 3√3 r_s/2 son exactamente los de Schwarzschild. No hay anillos de luz adicionales fuera del horizonte "
  "externo (comprobado en los 12 perfiles).")
FIG(BASE / "resultados_Q5" / "Q5_pasos19_20.png",
    "Figura 4. Izquierda: temperatura a K_α fijo (C2, Δ = 4). Derecha: potencial de fotones f/r², idéntico a Schwarzschild fuera de L_α.", 17)

# ---------------------------------------------------------------- 6
doc.add_heading("6. Qué se mantiene y qué cambia", level=1)
TAB(["Se mantiene", "Cambia"], [
    ["Exterior Schwarzschild exacto y esfera de fotones en 1.5 r_s", "Núcleo de Sitter asintótico (0.3 % a 0.8 L_α)"],
    ["Inicio de la regularización en K_Schw = K_α", "ξ: 1 → 1.27 (Δ1) … 2.36 (Δ8); K(0): 2K_α → 2ξ²K_α"],
    ["Mismo χₙ y mismo Δ; L_α fijado con ε = 10⁻⁴", "K_max entre 6 y 20 veces menor"],
    ["Dos horizontes, región atrapada estrecha", "Horizontes 0.2-0.5 % hacia dentro (Δ ≤ 4); hasta 0.4 % hacia fuera (Δ8)"],
    ["Escalado de raíz cuadrada universal", "γ₋ y T/T_S algo menores (C2 Δ1: −18 % y −17 %)"],
    ["Máximo de temperatura a K_α fijo; T → 0 en la extremalidad", "M_c a igual K0: entre −2 % y −14 %"],
    ["Déficit de la primera ley sencilla (F ≪ 1)", "La materia efectiva deja de ser materia: no hay campos"],
], widths=[8.2, 8.2])

# ---------------------------------------------------------------- 7
doc.add_heading("7. Salud de la teoría y limitaciones", level=1)
BUL([
    ("Sector esférico (todo lo que usa Alpha): ", "ecuaciones de segundo orden, teorema de Birkhoff y colapso de "
     "cáscaras y polvo que forma el agujero regular con rebote (Bueno, Cano, Hennigar y Murcia). Según la "
     "literatura, el espectro lineal en fondos máximamente simétricos es el de Einstein."),
    ("Abierto: ", "las perturbaciones no esféricas y la hiperbolicidad de las ecuaciones generales no se han estudiado, "
     "ni para estas teorías en general ni para este perfil. Teorías emparentadas tienen problemas conocidos: las de "
     "tipo Lovelock pierden hiperbolicidad a curvatura alta, y algunas regularizaciones escalar-tensor 4D presentan "
     "fantasmas en agujeros planos."),
    ("Acción covariante completa: ", "con h no analítica se apoya en la construcción de Borissova y Carballo-Rubio "
     "(2026), que no es única y contiene cocientes de invariantes de curvatura que pueden anularse en otros fondos."),
    ("Variante conservadora: ", "una h analítica, dentro de la clase publicada de Bueno-Cano-Hennigar-Murcia, evita la "
     "no analiticidad. A cambio, el exterior es Schwarzschild solo hasta ~10⁻¹¹ a 1.5 r_s y K_α deja de ser un umbral nítido."),
    ("Comunes a V2: ", "inestabilidad del horizonte interno (inflación de masa); la entropía de área es una "
     "hipótesis, no una entropía de Wald; no hay evaporación, retroacción ni calibración física de K_α."),
])
P("Formulación sugerida para el preprint: «La métrica Alpha, con el núcleo de Sitter alcanzado asintóticamente, es "
  "una solución de vacío de una gravedad cuasi-topológica en cuatro dimensiones, caracterizada por h(ψ) = ψ por "
  "debajo del umbral ψ_α = √(K_α/12) y por un polo en ψ = ξψ_α. El activador de curvatura se convierte en una "
  "condición sobre el autovalor angular del tensor de Riemann, y la masa es una constante de integración libre.» "
  "Se debe evitar la afirmación de que Alpha «se deriva de primeros principios».", italic=True)

# ---------------------------------------------------------------- 8
doc.add_heading("8. Reproducibilidad", level=1)
P("Todo el código está en accion_fundamental/opcion2_cuasitopologica/. Requiere Python con numpy, scipy, sympy y "
  "matplotlib. Para ejecutarlo desde la raíz del repositorio:")
EQ("python accion_fundamental/opcion2_cuasitopologica/ejecutar_todo.py")
TAB(["Paso", "Contenido", "Comprobaciones"], [
    ["Q1", "Ecuaciones QT, Riemann, regresiones y teoremas T-Q1 a T-Q5; contraste de la causalidad NED", f"{cuentas['Q1']['checks_pass']}/{cuentas['Q1']['checks_total']}"],
    ["Q2", "Familia QT-Alpha: 12 perfiles × 10 propiedades", f"{cuentas['Q2']['checks_pass']}/{cuentas['Q2']['checks_total']}"],
    ["Q3", "Comparación con V2 y la opción 1; la familia B como teoría QT", f"{cuentas['Q3']['checks_pass']}/{cuentas['Q3']['checks_total']}"],
    ["Q4", "Pasos 12, 16, 17, 19 y 20 con regresión de V2", f"{cuentas['Q4']['checks_pass']}/{cuentas['Q4']['checks_total']}"],
    ["Q5", "Pasos 7, 8 y 9 con regresión de V2; figuras", f"{cuentas['Q5']['checks_pass']}/{cuentas['Q5']['checks_total']}"],
], widths=[1.5, 12, 2.9])
P("Las comprobaciones son de consistencia y de regresión, no experimentos físicos independientes.", italic=True)

# ---------------------------------------------------------------- 9
doc.add_heading("Referencias", level=1)
for ref in [
    "P. Bueno, P. A. Cano, R. A. Hennigar, «Regular black holes from pure gravity», arXiv:2403.04827 (Phys. Lett. B, 2025).",
    "P. Bueno, P. A. Cano, R. A. Hennigar, Á. J. Murcia, «Dynamical formation of regular black holes», arXiv:2412.02742.",
    "P. Bueno, P. A. Cano, R. A. Hennigar, Á. J. Murcia, «Regular black hole formation in four-dimensional non-polynomial gravities», arXiv:2509.19016 (Phys. Rev. D, 2025).",
    "J. Borissova, R. Carballo-Rubio, «Regular black holes from pure gravity in four dimensions», arXiv:2602.16773.",
    "P. Bueno, R. A. Hennigar, M. G. Marrone, Á. J. Murcia, «The quasi-topological space of quasi-topological gravities», arXiv:2611.05485.",
    "J. G. Russo, P. K. Townsend, «Causal self-dual electrodynamics», Phys. Rev. D 109, 105023 (2024), arXiv:2401.06707.",
    "J. G. Russo, P. K. Townsend, «Black holes and causal nonlinear electrodynamics», arXiv:2601.07789.",
    "H. Reall, N. Tanahashi, B. Way, «Causality and hyperbolicity of Lovelock theories», arXiv:1406.3379.",
    "«Instability of regular planar black holes in four dimensions arising from an infinite sum of curvature corrections», arXiv:2507.11803.",
    "S. A. Hayward, «Formation and evaporation of nonsingular black holes», Phys. Rev. Lett. 96, 031103 (2006).",
]:
    doc.add_paragraph(ref, style="List Number")

doc.save(OUT)
print("Guardado", OUT)
soffice = shutil.which("soffice") or shutil.which("libreoffice")
if soffice:
    subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(HERE), str(OUT)],
                   check=False, capture_output=True, timeout=180)
    print("PDF:", (HERE / "QT_Alpha_documentacion.pdf").exists())
