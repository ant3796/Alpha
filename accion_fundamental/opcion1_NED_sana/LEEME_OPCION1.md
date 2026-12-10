# Opción 1: una electrodinámica no lineal **sana** para Alpha

**Fecha:** 4 de diciembre de 2026
**Estado:** exploración. No toca el preprint, ni `V1/`, ni `V2/`, ni los pasos A1-A4. Todo vive en `accion_fundamental/opcion1_NED_sana/` y solo **lee** `alpha_perfiles.py` y `alpha_lagrangiano.py` de la carpeta superior.

---

## 0. Resumen corto

| Pregunta | Respuesta |
|---|---|
| ¿Qué condición tiene que cumplir `m(r)` para que `L(F)` no tenga fantasma? | **`L_F ≥ 0` ⇔ `ρ'(r) ≤ 0` ⇔ `μ` es cóncava en la variable volumen `w = (r/R)³`.** Además `L(F) = (12M/R³)·dμ/dw`: el Lagrangiano es literalmente la densidad por unidad de volumen. |
| ¿Es compatible con un núcleo de Sitter exacto y Schwarzschild exacto, con la transición de V2 (`x = K_Schw/K_α ∈ [1, 1+Δ]`)? | **Sí, pero solo si `1 < ξ < √(1+Δ)`.** Con `ξ = 1` (V2) es imposible: generaliza el teorema del Paso 15. |
| ¿Hay una familia concreta? | **Sí, y muy simple:** `L(F) = (12Mξ/R³)·χ_n(s)`, con el **mismo** smoothstep `χ_n` de V2, aplicado a `L` en vez de a `μ`. `ξ` sale en forma cerrada (p. ej. C2 Δ=1: `ξ = 1533/2528 + 273√2/632 = 1.21729`). |
| ¿Se conservan el núcleo dS, el activador covariante y el exterior Schwarzschild? | **Sí, los tres exactamente.** La transición empieza en `F = F_α` (`K_Schw = K_α`) y el núcleo en `x = 1+Δ`, igual que en V2. |
| ¿Cuánto cambia respecto a V2? | El núcleo es un **22 % más denso** (Δ=1) y hasta un 118 % (Δ=8). `L_α` sube un 1.5 % a 4.8 %. `f(r)` cambia hasta 0.13 (Δ=1) dentro del agujero, y nada fuera de `R`. La curvatura máxima baja entre 8 y 40 veces (C2 Δ1: `3154 K_α → 301 K_α`). |
| ¿`L_F > 0` estrictamente en todas partes? | **Imposible** con un núcleo dS exacto de tamaño finito o con un exterior Schwarzschild exacto (ahí `L` es constante). Lo máximo es `L_F ≥ 0` con `L_F > 0` en toda la transición. La **familia B** (núcleo dS solo asintótico) consigue `L_F > 0` para todo `F > F_α`. |
| ¿Queda algún problema? | **Sí, uno nuevo y general:** la condición de la métrica efectiva de los fotones, `L_F + 2F·L_FF > 0`, falla siempre en algún rango de campo fuerte para **cualquier** NED con núcleo de Sitter (también Hayward, Bardeen, V2). Lo demuestro en el teorema T4. No lo arregla ningún perfil. |

**Total de comprobaciones:** S1 17/17, S2 142/142, S3 10/10 → **169/169 PASS** (consistencia y regresión contra A2/A3/Paso 15, no experimentos).

---

## 1. Cómo ejecutarlo

Desde la raíz del repositorio (PowerShell):

```powershell
python .\accion_fundamental\opcion1_NED_sana\ejecutar_todo.py
```

Tarda alrededor de 1 minuto. Requiere numpy, scipy, sympy y matplotlib.

| Archivo | Qué contiene |
|---|---|
| `alpha_sana.py` | Módulo común: familias A y B. Dado `ℓ(x)` monótono, deduce `ξ`, `μ(r)`, `L_α`, horizontes, curvatura y `L(F)`. |
| `paso_S1_condicion_y_teoremas.py` | Condición sobre `m(r)` y teoremas T1-T4, con sympy. Comprueba que en V2 la región donde `μ` no es cóncava es exactamente la ventana fantasma del Paso A2 (10 cifras). |
| `paso_S2_familia_sana.py` | Construye los 12 perfiles A (C2/C3/C4 × Δ=1,2,4,8) y 4 perfiles B, y les pasa 8 comprobaciones a cada uno. |
| `paso_S3_comparacion_V2.py` | Comparación cuantitativa con V2, condiciones de energía, métrica efectiva, masa extremal y la figura. |
| `resultados_S2/S2_perfiles.csv` | `ξ` exacto y numérico, `L`, `y_in`, horizontes, errores de cada perfil. |
| `resultados_S3/S3_comparacion_V2.csv` | Tabla completa V2 frente a sana. |
| `resultados_S3/S3_V2_vs_sana.png` | Figura: `L(F)`, `F·L_F`, densidad y `f(r)` para C2 Δ=1. |

---

## 2. La condición (T1)

Con `m'(r) = r²L/4` y `F = 2q²/r⁴` (Paso A1):

```
F·L_F = −(r/4)·dL/dr        →   ρ + p_t = F·L_F/8π = −(r/2)·ρ'(r)
```

Así que **`L_F ≥ 0` ⇔ la densidad no crece hacia fuera**. Es justo la NEC tangencial, como decía el Paso A1.

Con `m = M·μ(w)` y `w = (r/R)³ = x^{−1/2}` (fíjate que `x = K_Schw/K_α`):

```
L(F)  = (12M/R³) · μ'(w)
L_F   = −(9 M r⁷ / 2q²R⁶) · μ''(w)
```

**`L_F ≥ 0` ⇔ `μ(w)` es cóncava.** Es la forma más cómoda de verlo: la masa encerrada, como función del volumen, tiene que crecer cada vez más despacio.

Comprobación: en V2 la zona con `μ'' > 0` empieza en `s = 0.6652535166` para C2 Δ=1, el mismo número (10 cifras) que el borde de la ventana fantasma del Paso A2. Igual para C3 Δ=2 y C4 Δ=8.

---

## 3. Qué es posible y qué no

### T2: núcleo dS exacto + Schwarzschild exacto

En el núcleo `μ = ξw` (pendiente `ξ`), en el exterior `μ = 1` (pendiente 0), y la transición va de `w_in = (1+Δ)^{−1/2}` a `w = 1`. Si `μ` es cóncava, la pendiente baja de `ξ` a 0 sin subir nunca, así que:

```
0 ≤ 1 − ξ·w_in ≤ ξ·(1 − w_in)     ⇔     1 ≤ ξ ≤ √(1+Δ)
```

Si además `L` es continua (sin saltos en `F_α` ni en el borde del núcleo), las dos desigualdades son **estrictas**.

| Δ | Rango permitido de ξ | ξ de la familia A (C2 / C3 / C4) |
|---|---|---|
| 1 | (1, 1.414) | 1.2173 / 1.2190 / 1.2200 |
| 2 | (1, 1.732) | 1.3943 / 1.3989 / 1.4017 |
| 4 | (1, 2.236) | 1.6866 / 1.6974 / 1.7040 |
| 8 | (1, 3.000) | 2.1470 / 2.1688 / 2.1821 |

Con `ξ = 1` la única `μ` cóncava es densidad constante hasta `r = R` y luego un salto a cero: `L(F)` discontinua. **Por eso V2 tiene siempre una ventana fantasma**, sea cual sea el smoothstep. Es la versión NED del teorema del Paso 15.

**Si quieres conservar `ξ = 1` exacto** (la densidad del núcleo de V2), hay una salida: la desigualdad pasa a ser `ξ·w_in ≤ 1 ≤ ξ·w_ext`, que solo exige que la transición empiece **fuera** de `R`, es decir antes de que `K_Schw` llegue a `K_α`. Ejemplo calculado en S1 (C2, Δ=1): la transición va de `x = 0.527` a `x = 1.527` y empieza en `r = 1.113·R`. El umbral sigue siendo covariante (es un valor de `F`), pero `K_α` ya no marca el *inicio* de la regularización sino un punto intermedio. No lo he desarrollado más porque cambia la interpretación del activador; dime si te interesa.

### T3: `L_F > 0` estricto en todas partes

Un núcleo dS exacto (`m ∝ r³`) da `L = 2Λ` constante, y Schwarzschild exacto da `L = 0`. En ambos `L_F = 0`. Así que `L_F > 0` en **todo** `F` exige densidad estrictamente decreciente en todo `r`: núcleo dS solo asintótico y ningún tramo de vacío exacto. Si se renuncia solo al núcleo exacto (familia B), se consigue `L_F > 0` para todo `F > F_α` sin tocar el exterior Schwarzschild.

En el exterior `L_F = 0` es inevitable mientras se quiera Schwarzschild exacto (es el mismo problema de "sin límite de Maxwell" del Paso A2, §4.5).

### T4: la métrica efectiva (problema nuevo, no pedido)

Los fotones de una NED no siguen la métrica de fondo sino una métrica efectiva. La he deducido con sympy para el monopolo:

```
g_eff^{tt} = L_F·g^{tt},   g_eff^{rr} = L_F·g^{rr},   g_eff^{θθ} = (L_F + 2F·L_FF)·g^{θθ}
```

Para que tenga la signatura correcta (sin fantasma y con propagación hiperbólica) hacen falta `L_F > 0` **y** `L_F + 2F·L_FF > 0`. La segunda es `2√F·d(√F·L_F)/dF > 0`. Si se cumpliera para todo `F` grande, `L_F ≥ c/√F` y `L(F)` crecería como `√F` sin límite: **no habría núcleo de Sitter**. Conclusión: **toda NED con núcleo de Sitter viola esta condición en algún rango de campo fuerte**. S1 lo comprueba también para Hayward.

En números (fracción radial de la transición donde se cumple): V2 C2 Δ1 52 %, familia A C2 Δ1 62 %, familia B Δ1 3 %. No es un defecto de Alpha sino de toda la clase "NED con núcleo de Sitter". La conclusión que me parece honesta: la opción 1 elimina el fantasma de la NEC, pero la causalidad de las perturbaciones del campo en el núcleo sigue siendo un punto débil de cualquier realización NED. Esto refuerza el interés de la opción 2.

*Nota: la condición `L_F + 2F L_FF > 0` la he deducido aquí a partir de la métrica efectiva de Novello et al.; conviene contrastarla con la literatura de hiperbolicidad de NED antes de citarla.*

---

## 4. La familia sana A

```
L(F) = (12 M ξ / R³) · χ_n(s),      s = ((F/F_α)^{3/2} − 1)/Δ  ∈ [0, 1]

  F ≤ F_α                       →  L = 0                 → Schwarzschild exacto
  F ≥ F_α(1+Δ)^{2/3}            →  L = 12Mξ/R³ = ξ√(3K_α) → de Sitter exacto
  ξ = 1 / (w_in + I),  w_in = (1+Δ)^{−1/2},  I = (Δ/2)∫₀¹ χ_n(s)(1+Δs)^{−3/2} ds
```

La métrica sale integrando: núcleo `μ = ξ(r/R)³`; transición `μ = 1 − ξ·I(s)` con `I(s)` en forma cerrada; exterior `μ = 1`. `L_α` se fija como en V2: `L_c = max μ(z)/z`, `L = L_c(1+ε)^{−1/3}`, ε = 10⁻⁴.

**Comparado con V2 la construcción es la misma con un solo cambio**: el smoothstep interpola la *densidad* (el Lagrangiano) entre 0 y el valor del núcleo, en vez de interpolar la *masa*. Como `χ_n` es monótono, `L_F ≥ 0` sale gratis.

Lo que mejora además de la NEC:

- **`L` nunca sobrepasa el valor del núcleo** (en V2 llegaba a 2.2-5.0 veces).
- **Suavidad:** `L(F)` es exactamente `C^n` en las dos uniones (V2 C2 era solo `C¹` en el borde del núcleo).
- **Curvatura máxima** de 8 a 40 veces menor.
- **DEC y SEC** se cumplen en más parte de la transición (C2 Δ1: DEC 2 % → 9 %, SEC 74 % → 94 %).

Comprobaciones por perfil (S2, todos PASS): rango de ξ, masa total `= M` (error ≤ 10⁻¹⁵), forma cerrada frente a cuadratura (≤ 10⁻¹¹), verificación inversa desde `L(F)` sola (≤ 10⁻¹⁴), `L_F ≥ 0` en toda la malla y `> 0` en el interior de la transición, ecuación de Einstein θθ no usada en la construcción (error relativo ≤ 10⁻¹⁴), dos horizontes, clase de suavidad.

## 5. La familia sana B (núcleo asintótico)

```
L(F) = (12 M ξ / R³) · exp(−a/(x−1)),   x = (F/F_α)^{3/2} > 1;   L = 0 para F ≤ F_α
```

con `a = (Δ/2)·ln 2` (así vale la mitad del núcleo en `s = 1/2`, como `χ_n`). `L_F > 0` para todo `F > F_α`, `L` es `C^∞` en `F_α`, y cerca del centro `ρ = ρ₀[1 − a(r/R)⁶ + …]`: de Sitter con correcciones de orden `r⁶`. El exterior sigue siendo Schwarzschild exacto. `ξ` (densidad central) es algo mayor: 1.32 para Δ=1.

## 6. Cuánto se aparta de V2

C2, ε = 10⁻⁴ (tabla completa, también C3/C4, en `S3_comparacion_V2.csv`):

| Δ | ξ (A) | L_α/r_s V2 → A | y_in V2 → A | horizontes V2 | horizontes A | max\|Δf\| | K_max/K_α V2 → A | M_c V2 → A |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.217 | 1.0266 → 1.0415 (+1.5 %) | 0.915 → 0.928 | 0.9898, 0.9916 | 0.9834, 0.9858 | 0.13 | 3154 → 301 | 0.895 → 0.875 |
| 2 | 1.394 | 1.0498 → 1.0747 (+2.4 %) | 0.874 → 0.895 | 0.9830, 0.9853 | 0.9734, 0.9765 | 0.20 | 2929 → 175 | 0.865 → 0.835 |
| 4 | 1.687 | 1.0889 → 1.1272 (+3.5 %) | 0.833 → 0.862 | 0.9740, 0.9768 | 0.9612, 0.9648 | 0.28 | 3848 → 146 | 0.819 → 0.778 |
| 8 | 2.147 | 1.1495 → 1.2038 (+4.7 %) | 0.797 → 0.835 | 0.9643, 0.9675 | 0.9489, 0.9529 | 0.37 | 6451 → 167 | 0.755 → 0.705 |

(`M_c` en unidades `K_α = F_α = 1`, teoría universal del Paso A3. La relación `M = 0.2427·q^{3/2}` no cambia.)

Lectura en lenguaje llano: **fuera del radio `R` no cambia nada**. Dentro, el agujero es "un poco más compacto": el núcleo es más denso, los horizontes se mueven un 0.6-1.6 % hacia dentro y la masa extremal baja un 2-7 %. La mayor diferencia en `f` (0.13 para Δ=1) está en la zona del núcleo y procede de `ξ > 1`, que el teorema T2 hace inevitable. Los perfiles con Δ pequeño son los más parecidos a V2: para Δ → 0, `ξ ≈ 1 + Δ/4`.

---

## 7. Valoración honesta

**Lo que sí se consigue**

1. La condición exacta para no tener fantasma, en una forma muy simple (`μ` cóncava en `r³`), y la prueba de que V2 la viola siempre con `ξ = 1`.
2. Una familia explícita, en forma cerrada, con núcleo de Sitter exacto, activador covariante `K_α` y Schwarzschild exacto, con `L_F ≥ 0` en todas partes. Es más suave y tiene menos curvatura que V2.
3. Una variante con `L_F > 0` estricto para todo `F > F_α`.

**Lo que no**

1. `L_F = 0` en el núcleo y en el exterior es inevitable mientras ambos sean exactos (T3): ahí el campo no tiene término cinético.
2. La condición de la métrica efectiva `L_F + 2F L_FF > 0` falla en el borde del núcleo para cualquier NED con núcleo de Sitter (T4).
3. Siguen sin resolverse los problemas generales del Paso A2: sin límite de Maxwell, carga monopolar de origen desconocido, `M ∝ q^{3/2}`.
4. El precio respecto a V2 es `ξ > 1`: **la versión sana no es V2**, sino un Alpha con núcleo más denso. Si se adopta, los números de V2 que dependen del interior (horizontes, `L_α`, masa extremal) cambian algo.

**Cómo diría esto en un preprint:** *"exigir que la realización NED esté libre de fantasmas (L_F ≥ 0) equivale a que la masa encerrada sea cóncava en el volumen; con núcleo de Sitter y exterior de Schwarzschild exactos esto obliga a ξ > 1, y una familia explícita con ξ = ξ(Δ, n) en forma cerrada cumple la condición."*

## 8. Siguientes pasos que propondría

1. Decidir si la familia A sustituye a V2 en el modelo o se queda como apéndice "versión sana".
2. Opción 2 (gravedad cuasi-topológica): la familia B ya tiene un núcleo asintótico, uno de los dos requisitos que señalaba el Paso A3. Falta comprobar el otro (que `ψ(p)` sea monótona). Es un buen punto de partida.
3. Si interesa, desarrollar la variante con `ξ = 1` y transición que empieza fuera de `R` (§3).
