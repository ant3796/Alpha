# Opción 1 (NED sana) frente a opción 2 (gravedad cuasi-topológica)

**Fecha:** 4 de diciembre de 2026
**Para decidir:** con cuál de las dos realizaciones lagrangianas de Alpha nos quedamos.
Detalles: [`../opcion1_NED_sana/LEEME_OPCION1.md`](../opcion1_NED_sana/LEEME_OPCION1.md) y [`LEEME_OPCION2.md`](LEEME_OPCION2.md).

---

## 1. Recomendación

**Quedarnos con la opción 2, con la familia QT-Alpha (q = 4), y mencionar la opción 1 en una frase.**

Las dos opciones cambian la geometría de V2 casi lo mismo, así que la diferencia está en la teoría, y ahí la opción 2 gana con claridad:

1. **No añade materia.** Alpha pasa a ser una solución de vacío de una gravedad modificada. La opción 1 necesita un sector magnético oscuro sin límite de Maxwell y con una carga monopolar de origen desconocido.
2. **El defecto de la opción 1 está demostrado; los riesgos de la opción 2 están sin estudiar.** Toda NED con núcleo de Sitter viola la causalidad de campo fuerte (nuestro T4, que he contrastado: coincide con la condición de Russo-Townsend, y su resultado de 2026 descarta los agujeros magnéticos regulares causales). En la opción 2 no se conoce ningún defecto en simetría esférica, que es lo único que Alpha usa.
3. **El activador `K_α` queda mejor resuelto.** En la opción 1 es un umbral sobre un campo auxiliar. En la opción 2 es una condición sobre la propia curvatura: `K_Schw = 12·h(R^{θφ}_{θφ})²`.
4. **La masa es libre.** En la opción 1, `M ∝ q^{3/2}` está atada a la carga. En la opción 2 `M` es la constante de integración de siempre (Birkhoff).
5. **Encaja con la literatura más activa** sobre agujeros regulares (Bueno-Cano-Hennigar y colaboradores, 2024-2026, incluida la formación dinámica por colapso).

El precio: el núcleo de Sitter deja de ser exacto (es asintótico, pero idéntico a efectos prácticos: 0.3 % de desviación a 0.8 L_α), y la versión con umbral duro se apoya en una formulación 4D muy reciente (Borissova-Carballo-Rubio, febrero de 2026). Si preferimos ir sobre seguro, la **variante 2b** (h analítica, marco publicado en PRD) pierde el umbral nítido pero mantiene el exterior Schwarzschild hasta 10⁻¹¹.

**Cuándo elegiría la opción 1 en su lugar:** si queremos a toda costa un núcleo de Sitter exacto y una acción totalmente explícita y clásica (Einstein + `L(F)` en forma cerrada), aceptando un sector de materia exótico y el problema causal.

---

## 2. Tabla de comparación

### 2.1 Qué conserva cada una de V2

| Rasgo de V2 | Opción 1 (familia A) | Opción 2 (QT-Alpha) |
|---|---|---|
| Exterior Schwarzschild exacto | Sí | Sí (con `h` no analítica). La variante 2b: no exacto, `δf ≈ 10⁻¹¹` a 1.5 r_s |
| Transición desde `K_Schw = K_α` | Sí | Sí |
| Mismo smoothstep `χ_n` y mismo Δ | Sí (aplicado a la densidad) | Sí (aplicado a `ψ`, como en V2) |
| Núcleo de Sitter exacto | **Sí** | **No**: asintótico (`ξ − ψ̂ ∝ r²⁴`) |
| ξ = 1 | No: 1.217 (Δ=1) … 2.147 (Δ=8) | No: 1.271 (Δ=1) … 2.362 (Δ=8) |
| `g_tt g_rr = −1` | Sí (lo impone el monopolo) | Sí (lo impone la teoría) |
| Activador covariante | Sí: umbral de `F` | Sí: umbral de un autovalor de Riemann |

### 2.2 Cuánto se apartan de V2 (C2, ε = 10⁻⁴)

| Δ | | ξ | L_α/r_s | horizonte externo | max\|Δf\| | K_max/K_α | M_c |
|---|---|---|---|---|---|---|---|
| 1 | V2 | 1 | 1.0266 | 0.9916 | — | 3154 | 0.895 |
| | Opción 1 A | 1.217 | 1.0415 | 0.9858 | 0.129 | 301 | 0.875 |
| | Opción 2 QT | 1.271 | 1.0433 | 0.9875 | 0.141 | 466 | 0.873 |
| 2 | V2 | 1 | 1.0498 | 0.9853 | — | 2929 | 0.865 |
| | Opción 1 A | 1.394 | 1.0747 | 0.9765 | 0.200 | 175 | 0.835 |
| | Opción 2 QT | 1.463 | 1.0880 | 0.9804 | 0.197 | 348 | 0.820 |
| 4 | V2 | 1 | 1.0889 | 0.9768 | — | 3848 | 0.819 |
| | Opción 1 A | 1.687 | 1.1272 | 0.9648 | 0.283 | 146 | 0.778 |
| | Opción 2 QT | 1.808 | 1.1628 | 0.9748 | 0.259 | 390 | 0.742 |
| 8 | V2 | 1 | 1.1495 | 0.9675 | — | 6451 | 0.755 |
| | Opción 1 A | 2.147 | 1.2038 | 0.9529 | 0.369 | 167 | 0.705 |
| | Opción 2 QT | 2.362 | 1.2682 | 0.9716 | 0.320 | 567 | 0.652 |

(C3 y C4 en `resultados_Q3/Q3_comparacion.csv`; mismo patrón.)

**Lectura:** empate técnico. La opción 2 mueve menos los horizontes (−0.4 % frente a −0.6 % para Δ=1; para Δ=8 el horizonte QT queda incluso 0.4 % fuera del de V2) y tiene `max|Δf|` algo menor para Δ ≥ 4. La opción 1 da menos curvatura máxima y su `L_α` y `M_c` se parecen un poco más a V2. Fuera de `L_α`, ninguna cambia nada. Las dos bajan la curvatura máxima de V2 entre 5 y 40 veces.

### 2.3 Salud

| | Opción 1 (NED) | Opción 2 (QT) |
|---|---|---|
| Fantasma | Eliminado (`L_F ≥ 0`), pero `L_F = 0` en el núcleo y el exterior (campo sin dinámica) | No hay campo de materia; espectro lineal tipo Einstein en fondos máximamente simétricos (argumentado en la literatura) |
| Causalidad | **Violada, demostrado**: `L_F + 2F L_FF > 0` falla cerca del núcleo en toda NED con núcleo de Sitter (T4 = causalidad de campo fuerte de Russo-Townsend). Además la familia A viola la convexidad cerca de `F_α` | Sin problema conocido en simetría esférica. Hiperbolicidad general **sin estudiar** |
| Ecuaciones | Segundo orden (Einstein + NED) | Segundo orden en simetría esférica; fuera de ella, orden superior en general |
| Birkhoff, `M` | `M ∝ q^{3/2}` atada a la carga | Birkhoff demostrado en 4D; `M` libre |
| Dinámica | No estudiada | Colapso estudiado: forma el agujero regular, rebote |
| Riesgo principal | Ya materializado (causalidad) | Desconocido (perturbaciones no esféricas, denominadores de la acción 4D) |
| Común a las dos | Inestabilidad del horizonte interno (inflación de masa), igual que V2 | |

### 2.4 Plausibilidad física

- **Opción 1:** hace falta postular un U(1) oscuro con una carga monopolar en cada agujero negro, cuyo Lagrangiano es idénticamente cero en campo débil (no es electromagnetismo) y que no se propaga ni en el núcleo ni fuera. Funciona como "existencia matemática" (cualquier métrica de este tipo admite una NED, resultado de Bronnikov), pero es difícil de vender como física.
- **Opción 2:** la idea es que la gravedad cuántica genera una torre de correcciones de curvatura, y que resumada regulariza la singularidad sin materia. Es el escenario que más interés ha despertado desde 2024. El umbral duro de Alpha (GR exacta por debajo de `K_α`) es menos natural que una corrección suave, pero cabe en la formulación publicada.

### 2.5 Esfuerzo para el preprint

| | Opción 1 | Opción 2 |
|---|---|---|
| Acción | Explícita y cerrada: `L(F) = (12Mξ/R³)·χ_n(s)` | Explícita en simetría esférica vía `h(ψ)` (forma cerrada en el núcleo, inversión numérica en la ventana); la acción 4D completa se cita de Borissova-Carballo-Rubio |
| Cambios en los números de V2 | ξ ≈ 1.22, horizontes −0.6 %, `L_α` +1.5 % (Δ=1) | ξ ≈ 1.27, horizontes −0.4 %, `L_α` +1.6 % (Δ=1) |
| Cambio conceptual | Ninguno en la geometría (el núcleo sigue exacto) | "Núcleo de Sitter" pasa a "núcleo asintóticamente de Sitter" |
| Texto | Una sección corta + apéndice; hay que declarar la violación causal | Una sección + apéndice con `h(ψ)`, T-Q1/T-Q3/T-Q5; hay que declarar que la estabilidad no esférica está abierta |
| Riesgo con un árbitro | Alto: la causalidad NED es un punto conocido y atacable | Medio: dependencia de trabajos de 2025-2026 y del umbral no analítico |
| Estimación | ~1 día | ~2-3 días |

---

## 3. Un puente entre las dos

La métrica de la **familia B** de la opción 1 (densidad estrictamente decreciente, núcleo asintótico) es **a la vez** solución de una NED sin fantasma y de una QT con `h` convexa (NEC efectiva en todas partes) y C^∞. Si se quiere una sola geometría defendible desde los dos lados, esa es la candidata. Se aparta algo más de V2 que QT-Alpha (`max|Δf|` 0.175 frente a 0.141 para Δ=1), con horizontes prácticamente iguales (0.9876 frente a 0.9875) y la curvatura máxima más baja de todas (145 K_α).

---

## 4. Si decidimos la opción 2, siguientes pasos

1. Fijar el perfil: QT-Alpha (q = 4, más cercano a V2) o B (más suave, doble realización).
2. Rehacer las tablas de V2 que dependen del interior (horizontes, `L_α`, `M_c`, curvatura) con el perfil elegido.
3. Redactar la sección con la frase propuesta en `LEEME_OPCION2.md` §8 y la tabla de salud §6, citando las referencias verificadas.
4. Opcional: frecuencias cuasinormales de un campo de prueba en la métrica QT-Alpha, que es lo que la literatura hace ahora con estos agujeros.
