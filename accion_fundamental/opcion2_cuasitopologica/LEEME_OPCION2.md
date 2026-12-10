# Opción 2: Alpha como solución de vacío de una gravedad **cuasi-topológica**

**Fecha:** 4 de diciembre de 2026
**Estado:** exploración. No toca el preprint, ni `V1/`, ni `V2/`, ni los pasos A1-A4, ni `opcion1_NED_sana/`. Todo vive en `accion_fundamental/opcion2_cuasitopologica/` y solo **lee** `alpha_perfiles.py` (carpeta superior) y `opcion1_NED_sana/alpha_sana.py`. Los scripts no dejan `__pycache__` en esas carpetas.

La comparación con la opción 1 y la recomendación están en [`COMPARACION_OPCION1_vs_OPCION2.md`](COMPARACION_OPCION1_vs_OPCION2.md).

> **Decisión (10/12/2026): opción 2 con el perfil QT-Alpha (q = 4).** Las tablas de V2 que dependen del interior (pasos 12, 16, 17, 19 y 20) están rehechas en `paso_Q4_tablas_V2_con_QTAlpha.py` → `resultados_Q4/`. El script reproduce primero los valores publicados de V2 con el mismo código, como control (66/66 PASS). Los pasos 7, 8 y 9 (inflación de masa, ley de escala y universalidad) y las figuras están en `paso_Q5_inflacion_escala_figuras.py` → `resultados_Q5/` (7/7 PASS, también con regresión de V2). El documento explicativo completo está en `documento/QT_Alpha_documentacion.docx` y `.pdf`. El borrador de sección para el preprint está en [`BORRADOR_SECCION_PREPRINT.md`](BORRADOR_SECCION_PREPRINT.md).

---

## 0. Resumen corto

| Pregunta | Respuesta |
|---|---|
| ¿Hay una gravedad pura (sin materia) cuya solución sea Alpha? | **Sí, con dos cambios.** En **D = 4**, una gravedad cuasi-topológica (QT) no polinómica: `S = (1/16π)∫√(-g)[R + Σ α_n Z_n]`, que en simetría esférica se reduce a una sola función `h(ψ)`. No hace falta subir de dimensión. |
| ¿Cuál es la ecuación? | `r³ h(ψ) = 2M`, con `ψ = (1−f)/r²`. Schwarzschild es `h = ψ`. La teoría impone por sí misma `g_tt·g_rr = −1`, igual que Alpha. |
| ¿Por qué V2 tal cual no vale? | La ecuación obliga a que `ψ` decrezca **estrictamente** con `r`. V2 tiene `ψ` constante en el núcleo (dS exacto) y no monótona en el 51 % de la transición. **Teorema T-Q1: en una QT ningún núcleo de Sitter puede ser exacto a radio finito.** |
| ¿Qué hay que cambiar? | (1) Núcleo dS **asintótico** en vez de exacto. (2) Núcleo más denso: **ξ > 1** obligatorio (T-Q3). Con la familia QT-Alpha, `ξ = 1.271` para C2 Δ=1. |
| ¿Qué se conserva? | **Exterior Schwarzschild exacto**, la **transición que empieza exactamente en `K_Schw = K_α`**, el mismo smoothstep `χ_n` y el mismo `Δ`, `L_α` fijado igual que en V2 (ε = 10⁻⁴). |
| ¿Y el activador? | Se vuelve **un escalar de curvatura, sin campos**: `ψ = R^{θφ}{}_{θφ}` es un autovalor del tensor de Riemann, y en toda solución `K_Schw(r) = 48M²/r⁶ = 12·h(ψ)²` (T-Q5). El umbral es `h(R^{θφ}_{θφ}) = √(K_α/12)`. |
| ¿Cuánto se aparta de V2? | Casi lo mismo que la opción 1: `max|Δf|` 0.14 (Δ=1) a 0.36 (Δ=8), solo dentro de `L_α`. Horizontes un 0.4 % hacia dentro (opción 1: 0.6 %). Curvatura máxima 3154 → 466 K_α. |
| ¿Es sana? | En simetría esférica **sí, según lo publicado**: ecuaciones de segundo orden, teorema de Birkhoff, `M` libre, colapso que forma el agujero regular con rebote. Fuera de simetría esférica (perturbaciones, hiperbolicidad) **nadie lo ha estudiado todavía**. No hay campo de materia, así que no aparecen el fantasma ni el problema causal de los fotones de la opción 1. |
| ¿Precio teórico? | Un umbral duro con Schwarzschild exacto exige que `h` **no sea analítica** (T-Q2). Eso solo cabe en la formulación no polinómica de Borissova y Carballo-Rubio (febrero de 2026), que es muy reciente. Hay una variante con `h` analítica (clase de Bueno-Cano-Hennigar-Murcia 2025, mejor establecida) que pierde el umbral duro: el exterior es Schwarzschild salvo `δf ≈ 10⁻¹¹` a 1.5 r_s. |
| Sorpresa útil | **La métrica de la familia B de la opción 1 es también solución exacta de una QT**, con `h` convexa (condición de energía nula en todas partes). Una misma geometría con dos realizaciones. |

**Comprobaciones:** Q1 25/25, Q2 121/121, Q3 33/33, Q4 66/66, Q5 7/7 → **252/252 PASS**. Son comprobaciones de consistencia y de regresión (contra el Paso A3, la opción 1 y soluciones publicadas), no experimentos.

---

## 1. Cómo ejecutarlo

Desde la raíz del repositorio (PowerShell):

```powershell
python .\accion_fundamental\opcion2_cuasitopologica\ejecutar_todo.py
```

Tarda alrededor de 2 minutos. Requiere numpy, scipy, sympy y matplotlib.

| Archivo | Qué contiene |
|---|---|
| `alpha_qt.py` | Módulo común: la familia QT-Alpha (`PerfilQT`), su función característica `h(ψ)`, la métrica, la curvatura y la variante analítica (`PerfilQTAnalitico`). |
| `paso_Q1_teoremas.py` | Con sympy: acción reducida, tensor de Riemann, regresiones (Schwarzschild, Hayward, Bueno-Cano-Hennigar-Murcia) y los teoremas T-Q1 a T-Q5. También contrasta el T4 de la opción 1 con la literatura. |
| `paso_Q2_familia_qt.py` | Construye los 12 perfiles (C2/C3/C4 × Δ = 1, 2, 4, 8) y pasa 10 comprobaciones a cada uno. Tabla de `ξ_min` según `q`. |
| `paso_Q4_tablas_V2_con_QTAlpha.py` | Pasos 12, 16, 17, 19 y 20 de V2 recalculados con QT-Alpha, con regresión previa contra los valores publicados de V2. |
| `paso_Q5_inflacion_escala_figuras.py` | Pasos 7, 8 y 9 de V2 con QT-Alpha (regresión previa de V2) y figuras de los pasos 7-20. |
| `geometria_comun.py` | Geometría común a Q4 y Q5 (horizontes, κ, curvatura, anillos de luz para V2 y QT-Alpha). |
| `paso_Q3_comparacion.py` | Comparación con V2 y con las familias A y B de la opción 1. Reconstruye la `h` de la familia B. Variante analítica. Figura. |
| `resultados_Q2/Q2_perfiles.csv` | ξ, L, horizontes, curvatura, masa extremal de los 12 perfiles. |
| `resultados_Q3/Q3_comparacion.csv` | V2, opción 1 A y opción 2 lado a lado, 12 perfiles. |
| `resultados_Q3/Q3_V2_opcion1_opcion2.png` | Figura: `ψ(p)`, `h(u)`, `f(r)` y la densidad efectiva (C2, Δ=1). |

---

## 2. La gravedad cuasi-topológica en lenguaje llano

Einstein usa solo `R`. Las teorías cuasi-topológicas añaden una **torre infinita** de términos de curvatura `Z_n` (de orden `n` en Riemann) elegidos con cuidado para que, en simetría esférica, las ecuaciones sigan siendo de **segundo orden**. Bueno, Cano y Hennigar (2024) mostraron que, sumando la torre entera, la singularidad de Schwarzschild desaparece **sin añadir materia**: el agujero negro tiene un núcleo de Sitter.

Toda la teoría queda resumida, en simetría esférica, en una función de una variable:

```
h(ψ) = ψ + Σ (coeficientes)·ψⁿ,      ψ = (1 − f)/r²,      r³·h(ψ) = 2M
```

- Si `h(ψ) = ψ` se recupera Schwarzschild.
- Si `h` crece y **diverge** en un valor `ψ₀`, entonces `ψ → ψ₀` cuando `r → 0`: `f ≈ 1 − ψ₀r²`, un núcleo de Sitter.
- Ejemplo: `h = ψ/(1 − αψ)` da exactamente Hayward. `h = ψ/√(1 − α²ψ²)` da la solución 4D de Bueno-Cano-Hennigar-Murcia (2025).

Comprobado en Q1 con sympy (las tres regresiones pasan).

**Dimensión.** La construcción original con términos polinómicos funciona en D ≥ 5. En D = 4 hay dos formulaciones recientes que dan la misma ecuación `r³h(ψ) = 2M`: Bueno-Cano-Hennigar-Murcia (2025), con `h` serie de potencias, y Borissova-Carballo-Rubio (2026), donde **`h` puede ser una función arbitraria, no necesariamente analítica** (lo dicen explícitamente en su sección III D y IV). **Alpha se queda en D = 4.**

### 2.1 La conexión con Alpha

Alpha ya tiene esta estructura sin saberlo. Con `K_α` universal, `ψ` de Alpha depende de `r` y `M` solo a través de `p = 2M/r³`, que es precisamente el `ψ` de Schwarzschild. Así que Alpha **sería** una solución QT si la relación `p ↦ ψ` se pudiera invertir para dar `h`. El Paso A3 vio que no se puede, por dos motivos. Aquí se demuestra que esos dos motivos son inevitables y qué hay que cambiar como mínimo.

---

## 3. Teoremas (Paso Q1)

### T-Q1: no existe núcleo de Sitter exacto

Derivando `r³h(ψ) = 2M`:

```
ψ'(r) = −3·h(ψ) / (r·h'(ψ))
```

Con masa positiva `h > 0`, y si `h` es una función (`h'` finita), **`ψ' < 0` en todo `r`**. Un núcleo dS exacto es `ψ` constante en un intervalo, que pediría `h' = ∞` en un intervalo: `h` dejaría de ser una función. El valor del núcleo solo se alcanza en `r → 0`.

Esto confirma y endurece el Paso A3. **Ninguna teoría cuasi-topológica da un núcleo de Sitter exacto a radio finito.** (Un trabajo de noviembre de 2026 sobre el espacio de teorías QT llega a la conclusión complementaria de que toda solución regular de masa positiva tiene núcleo de Sitter, siempre asintótico.)

### T-Q2: umbral duro ⇔ `h` no analítica

Schwarzschild exacto para `r ≥ L_α` equivale a `h(ψ) = ψ` para `ψ ≤ ψ_α`. Si `h` es analítica (una serie de potencias convergente, como en las QT polinómicas), el teorema de identidad obliga a `h ≡ ψ` en todas partes: no hay regularización. Por tanto **el exterior exacto + umbral de Alpha solo cabe con `h` no analítica**, es decir, en la formulación de Borissova-Carballo-Rubio.

### T-Q3: el núcleo tiene que ser más denso que en V2 (ξ > 1)

En el umbral `ψ = ψ_α` (continuidad con el exterior). Como `ψ` crece estrictamente hacia dentro, el núcleo tiene `ψ_núcleo > ψ_α`, es decir **`ξ > 1`**. V2 tiene `ξ = 1`. A diferencia de la opción 1 (`ξ < √(1+Δ)`), aquí no hay cota superior.

### T-Q4: densidad efectiva, condición de energía y relación con la opción 1

Aunque no hay materia, se puede leer un "tensor efectivo" (el de V2) a partir de la métrica:

```
ρ      = 3(ψ − h/h')                        (normalización de V2: ρ̂ = μ'/r²)
ρ'     = 3·ψ'·h·h''/h'²      →   NEC tangencial (ρ' ≤ 0)  ⇔  h'' ≥ 0
ρ̄ − ρ  = 3h/h' > 0           →   en una QT la densidad local es siempre menor que la media
```

La segunda línea coincide con lo publicado (NEC ⇔ `h` convexa). Juntando con la opción 1:

| Condición | En lenguaje de densidad | En lenguaje de `h` |
|---|---|---|
| Ser solución de alguna QT | `ρ < ρ̄` (densidad local menor que la media) | `h' > 0` |
| Opción 1 sana (`L_F ≥ 0`) | `ρ' ≤ 0` (densidad no crece hacia fuera) | `h'' ≥ 0` |

Y `ρ' ≤ 0` implica `ρ ≤ ρ̄` (identidad integral, comprobada con sympy). Consecuencia: **toda métrica de la opción 1 con densidad estrictamente decreciente es también solución de una QT**. La familia B lo es; la familia A no, porque su núcleo es exacto.

### T-Q5: el activador se vuelve geométrico

Para `ds² = −f dt² + dr²/f + r²dΩ²`, sympy da `R^{θφ}{}_{θφ} = (1−f)/r² = ψ`: **ψ es un autovalor del tensor de Riemann** (el del plano de las esferas). En toda solución, `r³h(ψ) = 2M`, así que

```
K_Schw(r) = 48 M²/r⁶ = 12 · h(R^{θφ}_{θφ})²
```

El activador de Alpha, que en la métrica era "la curvatura que tendría Schwarzschild a ese radio" (no covariante, Paso A3), es aquí una **función local de la curvatura real**. El umbral es `h(ψ) = ψ_α = √(K_α/12)`. Sin campos auxiliares, sin carga `q`, y la masa `M` es una constante de integración libre.

*Matiz honesto:* `ψ` es un autovalor de Riemann bien definido en simetría esférica. Para escribir la acción en cualquier espaciotiempo, Borissova-Carballo-Rubio lo expresan con cocientes de invariantes de curvatura; esa extensión no es única y puede tener denominadores que se anulan en otros fondos.

---

## 4. La familia QT-Alpha (Paso Q2)

### 4.1 Definición

Mismas variables que V2: `x = K_Schw/K_α = p̂²`, `s = (x−1)/Δ` recortado a `[0,1]`, `ψ̂ = ψ/ψ_α`.

```
V2:        ψ̂ = (1 − χ_n(s))·√x  +  χ_n(s)·ξ                  (núcleo dS exacto, ξ = 1)
QT-Alpha:  ψ̂ = (1 − χ_n(s))·√x  +  χ_n(s)·Ψ_q(x)
           Ψ_q(x) = ξ·√x / (x^q + ξ^{2q} − 1)^{1/(2q)}
```

**Un solo cambio respecto a V2:** el valor constante del núcleo `ξ` se sustituye por `Ψ_q(x)`, que vale 1 en el umbral y tiende a `ξ` hacia dentro. `Ψ_q` es exactamente el núcleo de una teoría QT regular conocida; para `q = 1` es la de Bueno-Cano-Hennigar-Murcia (2025). Su función característica, en forma cerrada:

```
h_núcleo(u) = u · [ (ξ^{2q} − 1) / (ξ^{2q} − u^{2q}) ]^{1/(2q)},      u = ψ/ψ_α
```

La teoría completa es:

```
h(ψ) = ψ                      para ψ ≤ ψ_α             (relatividad general exacta)
h(ψ) = inversa de la ventana  para ψ_α < ψ < Ψ_q(1+Δ)·ψ_α
h(ψ) = ψ_α · h_núcleo(ψ/ψ_α)  dentro                    (polo en ψ = ξψ_α)
```

### 4.2 Cómo se fija ξ

Con `ξ` pequeño, la mezcla con `χ_n` vuelve a dejar `ψ̂` no monótona (el problema de V2). Hay un valor mínimo `ξ_min(n, Δ, q)` por encima del cual `ψ̂` es estrictamente creciente y `h` existe. Tabla para C2:

| Δ | q = 1 | q = 2 | q = 3 | **q = 4** | q = 6 |
|---|---|---|---|---|---|
| 1 | 1.594 | 1.342 | 1.276 | **1.251** | 1.238 |
| 2 | 1.828 | 1.523 | 1.458 | **1.443** | 1.451 |
| 4 | 2.228 | 1.847 | 1.788 | **1.788** | 1.821 |
| 8 | 2.871 | 2.377 | 2.326 | **2.342** | 2.403 |

Elijo **`q = 4`**: es el que da el ξ más bajo (lo más parecido a V2) o queda a menos de 0.025 de él en los 12 perfiles. Trabajo con `ξ = ξ_min + 0.02` para que `h'` esté acotada en la transición.

### 4.3 Propiedades comprobadas (10 por perfil, 12 perfiles)

1. `ξ > ξ_min > 1`.
2. `ψ̂(x)` estrictamente creciente en una malla densa hasta `x = 10⁸`: **`h` es una función**.
3. Inversión `h(ψ̂(x)) = √x` con error relativo ≤ 10⁻⁷.
4. En el núcleo, la `h` obtenida invirtiendo numéricamente coincide con la forma cerrada (≤ 10⁻⁹).
5. **Ecuación de campo** `r³h(ψ) = 2M`, con `ψ` leída de la métrica: error ≤ 10⁻⁷ (más cerca del centro `h` está mal condicionada junto al polo, como es de esperar).
6. **Exterior Schwarzschild exacto** para `r ≥ L_α` (error 0 en doble precisión).
7. **Núcleo dS asintótico**: `ξ − ψ̂ ∝ r^{24}` (pendiente 6q medida = 24.000) y `K(0) = 2ξ²K_α`. En la práctica es de Sitter: desviación relativa 0.3 % a `r = 0.8 L_α` y 4×10⁻⁶ a `0.6 L_α` (C2 Δ=1).
8. Kretschmann acotado, dos horizontes, `f > 0` fuera.
9. `h` es **exactamente Cⁿ**, como el smoothstep de V2 (sympy en las dos uniones).
10. Masa ADM = M.

La condición de energía nula efectiva (`h'' ≥ 0`) se cumple en el 94-96 % de la transición. En una QT esto **no** indica fantasma (no hay campo de materia); solo describe el tensor efectivo, igual que en V2.

### 4.4 Números (C2, ε = 10⁻⁴; los 12 perfiles en `Q3_comparacion.csv`)

| Δ | ξ QT | L_α/r_s V2 → QT | horizontes V2 | horizontes QT | max\|Δf\| | K_max/K_α V2 → QT | M_c V2 → QT |
|---|---|---|---|---|---|---|---|
| 1 | 1.271 | 1.0266 → 1.0433 | 0.9898, 0.9916 | 0.9852, 0.9875 | 0.141 | 3154 → 466 | 0.895 → 0.873 |
| 2 | 1.463 | 1.0498 → 1.0880 | 0.9830, 0.9853 | 0.9778, 0.9804 | 0.197 | 2929 → 348 | 0.865 → 0.820 |
| 4 | 1.808 | 1.0889 → 1.1628 | 0.9740, 0.9768 | 0.9719, 0.9748 | 0.259 | 3848 → 390 | 0.819 → 0.742 |
| 8 | 2.362 | 1.1495 → 1.2682 | 0.9643, 0.9675 | 0.9686, 0.9716 | 0.320 | 6451 → 567 | 0.755 → 0.652 |

`M_c` en unidades `K_α = 1` (teoría universal). Fuera de `L_α` no cambia nada.

---

## 5. Otras realizaciones QT (Paso Q3)

### 5.1 La familia B de la opción 1 es también una teoría QT

Su densidad es estrictamente decreciente, así que por T-Q4 es solución QT. Se reconstruye su `h` numéricamente: `h' ≥ 1` y `h'' ≥ 0` en el 100 % del rango, para Δ = 1, 2, 4, 8. Es decir: la misma métrica es solución de **una NED sin fantasma** (opción 1) y de **una gravedad cuasi-topológica con NEC efectiva en todas partes** (opción 2). Su `h` es C^∞.

| Δ | ξ | L_α/r_s | horizontes | max\|Δf\| vs V2 C2 | K_max/K_α | M_c |
|---|---|---|---|---|---|---|
| 1 | 1.321 | 1.0267 | 0.9849, 0.9876 | 0.175 | 145 | 0.894 |
| 8 | 2.274 | 1.1409 | 0.9509, 0.9556 | 0.455 | 28 | 0.764 |

Se aparta algo más de V2 que QT-Alpha (núcleo con una caída más lenta), pero tiene la curvatura máxima más baja de todas.

### 5.2 Variante 2b: `h` analítica, sin umbral duro

`h(u) = u·(1 − (u/ξ)^{2q})^{−1/(2q)} = u + u^{2q+1}/(2qξ^{2q}) + …`. Es una serie de potencias con coeficientes positivos, sin término `ψ²` y con radio de convergencia `ξ`, así que entra en la clase de Bueno-Cano-Hennigar-Murcia (2025) y su teorema de regularidad se aplica directamente. El exterior ya no es exacto. Ajustando ξ a V2 (C2 Δ=1):

| q | ξ | horizontes | max\|Δf\| | δf a 1.5 r_s | δf a 2 r_s |
|---|---|---|---|---|---|
| 4 | 1.933 | 0.9486, 0.9525 | 0.236 | 7×10⁻⁷ | 6×10⁻¹⁰ |
| 8 | 1.926 | 0.9735, 0.9764 | 0.164 | 2×10⁻¹¹ | < 10⁻¹⁵ |
| 12 | 1.712 | 0.9821, 0.9844 | 0.133 | 9×10⁻¹⁶ | < 10⁻¹⁵ |

Es la opción más conservadora en cuanto a teoría (marco publicado en PRD), a cambio de que `K_α` deje de ser un umbral nítido y pase a ser la escala donde las correcciones se vuelven de orden 1.

---

## 6. Salud de la teoría (según la literatura)

| Aspecto | Estado | Fuente |
|---|---|---|
| Ecuaciones en simetría esférica | Segundo orden (teoría de Horndeski 2D reducida) | BCH 2024; BCH-Murcia 2025; Borissova-Carballo-Rubio 2026 |
| Birkhoff | Demostrado en 4D no polinómica (BCH-Murcia 2025); en D ≥ 5 comprobado en D = 5, 6 | ídem |
| Espectro lineal en fondos máximamente simétricos | Solo el gravitón sin masa, como en Einstein (argumentado; el caso Minkowski con un matiz técnico por denominadores) | BCH-Murcia 2025 |
| Formación dinámica | Colapso de cáscaras y polvo: rebote, sin singularidad, horizontes solo por encima de una masa crítica | BCH-Murcia, arXiv:2412.02742 y 2509.19016 |
| Perturbaciones no esféricas, hiperbolicidad | **Sin estudiar**. Las teorías tipo Lovelock pierden hiperbolicidad a curvatura alta (Reall-Tanahashi-Way 2014); regularizaciones 4D emparentadas (escalar-tensor) tienen fantasmas en agujeros planos (arXiv:2507.11803) | — |
| Denominadores en la acción 4D | Pueden anularse en algunos fondos; los autores no saben si todas las teorías son singulares | BCH-Murcia 2025 |
| Horizonte interno (inflación de masa) | Problema común a todo agujero regular con dos horizontes, también V2 y la opción 1 | Carballo-Rubio et al. 2018 (de memoria) |
| Campos de materia, fotones | No hay: los problemas de fantasma y causalidad de la opción 1 no existen aquí | — |

**Lectura:** en el sector esférico, que es todo lo que Alpha usa, la teoría es sana según lo publicado. El riesgo está en lo que todavía no se ha calculado (perturbaciones generales), no en un defecto demostrado. En la opción 1 ocurre lo contrario: el defecto causal está demostrado.

---

## 7. Contraste del T4 de la opción 1 con la literatura

Pedido en el encargo. Con el convenio de la opción 1 (`S = (1/16π)∫(R − L(F))`) y el de Russo-Townsend (`L_RT(S)`, `S = −F_μνF^μν/4`), sympy da:

```
L_F = L_S,      L_F + 2F·L_FF = L_S + 2S·L_SS,      L_FF = −L_SS/4
```

Así que **la condición `L_F + 2F L_FF > 0` de la opción 1 es exactamente la condición de causalidad de campo fuerte de Russo y Townsend** (PRD 109, 105023, 2024; arXiv:2401.06707). En arXiv:2601.07789 (2026) demuestran que, con causalidad y límite de Maxwell, **no existen agujeros negros magnéticos regulares**. El T4 de la opción 1 llega a lo mismo para núcleos de Sitter **sin suponer límite de Maxwell**, que es el caso de Alpha. Consistente, y con un supuesto menos. Además, Russo-Townsend piden convexidad (`L_SS ≥ 0`, es decir `L_FF ≤ 0`) para la causalidad de campo débil; la familia A de la opción 1 la viola cerca de `F_α`, donde el smoothstep es convexo.

---

## 8. Cómo podría decirse en un preprint

*"La métrica Alpha, con el núcleo de Sitter alcanzado asintóticamente, es una solución de vacío de una gravedad cuasi-topológica en cuatro dimensiones, caracterizada por h(ψ) = ψ por debajo del umbral ψ_α = √(K_α/12) y por un polo en ψ = ξψ_α. El activador de curvatura se convierte en una condición sobre el autovalor angular del tensor de Riemann, K_Schw = 12h(ψ)², y la masa es una constante de integración libre. Exigir que h exista obliga a ξ > 1."*

No: *"Alpha se deriva de primeros principios"*. La teoría está fijada en simetría esférica; su comportamiento fuera de ella está abierto.

---

## 9. Referencias (verificadas en arXiv el 4/12/2026 salvo indicación)

- P. Bueno, P. A. Cano, R. A. Hennigar, *Regular black holes from pure gravity*, arXiv:2403.04827 (Phys. Lett. B, 2025).
- P. Bueno, P. A. Cano, R. A. Hennigar, Á. J. Murcia, *Dynamical formation of regular black holes*, arXiv:2412.02742.
- P. Bueno, P. A. Cano, R. A. Hennigar, Á. J. Murcia, *Regular black hole formation in four-dimensional non-polynomial gravities*, arXiv:2509.19016 (Phys. Rev. D, 2025).
- J. Borissova, R. Carballo-Rubio, *Regular black holes from pure gravity in four dimensions*, arXiv:2602.16773.
- P. Bueno, R. A. Hennigar, M. G. Marrone, Á. J. Murcia, *The quasi-topological space of quasi-topological gravities*, arXiv:2611.05485 (NEC ⇔ h convexa; todo núcleo regular de masa positiva es de Sitter).
- J. G. Russo, P. K. Townsend, *Causal self-dual electrodynamics*, Phys. Rev. D 109, 105023 (2024), arXiv:2401.06707; *Black holes and causal nonlinear electrodynamics*, arXiv:2601.07789.
- H. Reall, N. Tanahashi, B. Way, *Causality and hyperbolicity of Lovelock theories*, arXiv:1406.3379.
- arXiv:2507.11803, *Instability of regular planar black holes in four dimensions arising from an infinite sum of curvature corrections*.
- R. Carballo-Rubio et al., *On the viability of regular black holes*, 2018 (de memoria, verificar).
