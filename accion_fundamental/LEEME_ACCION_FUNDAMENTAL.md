# Alpha: ¿se puede derivar la métrica de una acción fundamental?

**Fecha:** 2 de diciembre de 2026
**Estado:** exploración. No toca el preprint, ni `V1/`, ni `V2/`, ni GitHub. Todo vive en esta carpeta `accion_fundamental/`, que Git ve como carpeta nueva sin seguimiento: tú decides si la subes.

---

## 0. Resumen corto

| Pregunta | Respuesta |
|---|---|
| ¿Existe una acción covariante cuya solución sea **exactamente** la métrica Alpha V2? | **Sí.** Einstein + electrodinámica no lineal (NED) con un monopolo magnético: `S = (1/16π)∫√(-g)[R − L(F)]`. |
| ¿Tiene una fórmula cerrada? | **Sí:** `L(F) = (24M/R³)·[(x^{3/2} − ξx)·χ'(s)/Δ + (ξ/2)·χ(s)]`, con `x = (F/F_α)^{3/2}`, `s = (x−1)/Δ`. |
| ¿Se resuelve el problema de covariancia del activador `K_α`? | **Sí, dentro de NED.** `K_Schw/K_α` resulta ser exactamente `(F/F_α)^{3/2}`: un cociente de invariantes del campo. |
| ¿Una sola teoría para todas las masas? | **Sí, si `K_α` es una constante universal.** Las soluciones se etiquetan con la carga `q`, con `M ∝ q^{3/2}`. Por debajo de `M_c = (3/4K_α)^{1/4}·L_c^{−3/2}` no hay horizonte. |
| ¿Es electromagnetismo ordinario? | **No.** `L(F) ≡ 0` para campos débiles: no hay límite de Maxwell. Tendría que ser un sector U(1) oculto. |
| ¿Es una teoría sana? | **No del todo.** Hay una ventana de campo con `L_F < 0` (fantasma; es la misma región donde falla la NEC) y regiones con `L_F = 0` (sin dinámica). |
| ¿Sirve un campo escalar? | **No.** Ningún escalar estático `P(X,φ)` puede generar una métrica con `g_tt·g_rr = −1` salvo una constante cosmológica (demostrado). |
| ¿Sirve la gravedad cuasi-topológica? | **Estructuralmente se parece mucho, pero Alpha tal cual no encaja.** El núcleo de Sitter exacto y la parte no monótona de la transición lo impiden. |

**Validación cruzada importante:** la fracción radial con `L_F ≥ 0` calculada desde la acción reproduce **las 12** "WEC fractions" del Paso 15 con 8 cifras (C2/C3/C4 × Δ = 1, 2, 4, 8). Eso confirma de forma independiente los números de V2.

**Total de comprobaciones:** A1 13/13, A2 71/71, A3 13/13, A4 6/6 → **103/103 PASS** (son comprobaciones de consistencia y regresión, no experimentos físicos).

---

## 1. Cómo ejecutarlo

Desde la raíz del repositorio (PowerShell):

```powershell
python .\accion_fundamental\ejecutar_todo.py
```

o cada paso por separado (`python .\accion_fundamental\paso_A2_reconstruccion_LF_alpha.py`, etc.). Requiere numpy, scipy, sympy y matplotlib, que ya tienes en el PC del trabajo. Tarda unos 20 s en total. Los resultados se escriben en `accion_fundamental/resultados_A2/` y `resultados_A3/`.

| Archivo | Qué contiene |
|---|---|
| `alpha_perfiles.py` | Métrica Alpha V2 reescrita con sympy (C2/C3/C4, Δ, ξ, ε). Test de regresión: `L = 1.026614035046…` del Paso 12. |
| `alpha_lagrangiano.py` | El `L(F)` reconstruido, en forma numéricamente estable. |
| `paso_A1_ecuaciones_NED.py` | Deduce desde cero las ecuaciones Einstein+NED. Tests: Maxwell → Reissner-Nordström, Hayward ida y vuelta. |
| `paso_A2_reconstruccion_LF_alpha.py` | La reconstrucción de Alpha: fórmula, uniones, condiciones de energía, regresión contra el Paso 15 y verificación inversa. |
| `paso_A3_covariancia_umbral.py` | El problema del activador `K_α`, la teoría universal y el test cuasi-topológico. |
| `paso_A4_campo_escalar.py` | Teorema de no-existencia para campos escalares. |

---

## 2. La idea en lenguaje llano

Tu métrica Alpha es "geometría a la carta": eliges `m(r)` y obtienes `f(r)`. Las ecuaciones de Einstein te dicen entonces qué materia haría falta (el "tensor efectivo" de V2). Una **acción fundamental** da la vuelta al razonamiento: fijas una teoría (un Lagrangiano) y la métrica sale como **solución** de sus ecuaciones.

La electrodinámica no lineal es el truco estándar de la literatura (Ayón-Beato–García 1998, Bronnikov 2001, Fan–Wang 2016). Funciona por una razón sencilla: para un monopolo magnético `F_θφ = q sinθ`, el invariante `F = F_μν F^μν = 2q²/r⁴` es **monótono en r**. Así que "una función de r" y "una función de F" son la misma cosa, y cualquier `m(r)` se puede reescribir como un `L(F)`.

---

## 3. Paso A1: ecuaciones (sympy, desde cero)

Con `S = (1/16π)∫√(-g)[R − L(F)]` y `f = 1 − 2m(r)/r`:

- `G^t_t = G^r_r = −2m'/r²` y `G^θ_θ = −m''/r`
- Lado de materia: `RHS^t_t = −L/2` y `RHS^θ_θ = F·L_F − L/2`
- La ecuación NED `∇_μ(L_F F^μν) = 0` se cumple sola con el ansatz magnético.

**Resultado clave:** `m'(r) = r²·L(F)/4`. La ecuación θθ se sigue de la tt (Bianchi).

Diccionario con V2 (r_s = 1): `L(F(y)) = 2ρ̂(y) = 2μ'(y)/y²`.

Condiciones de energía en lenguaje NED:

- `ρ = L/16π` (WEC parte 1 ⇔ `L ≥ 0`)
- `p_r = −ρ`
- `ρ + p_t = F·L_F/8π` (**NEC tangencial ⇔ `L_F ≥ 0`**)

Controles: con `L = F` sale Reissner-Nordström magnético. Hayward se reconstruye y se integra de vuelta exactamente (y, como Alpha, tampoco tiene límite de Maxwell: `L ~ F^{3/2}`).

---

## 4. Paso A2: el Lagrangiano de Alpha

### 4.1 Fórmula

Con `R = L_α` (en unidades físicas), `F_α = 2q²/R⁴`, `x = (F/F_α)^{3/2}` y `s = (x−1)/Δ`:

```
L(F) = (24 M / R³) · [ (x^{3/2} − ξ x) · χ'(s)/Δ  +  (ξ/2) · χ(s) ]

  F ≤ F_α                 (r ≥ R, exterior)  →  L = 0              → Schwarzschild exacto
  F ≥ F_α (1+Δ)^{2/3}     (núcleo)           →  L = 12Mξ/R³ = 2Λ   → de Sitter exacto
```

Se comprueba **simbólicamente**, para los 12 perfiles, que esta fórmula es idéntica a `4m'(r)/r²` con `r = R·x^{−1/6}`.

### 4.2 Verificación inversa

Se toma `L` escrita **solo** en función de `F`, se integra `m' = r²L(F(r))/4` desde `r = 0` y se compara con `Mμ(r)` de `alpha_perfiles.py`. Error máximo: entre 2×10⁻¹⁶ y 2×10⁻¹⁵. Masa total: 0.500000000000000 (= M). La constante de integración debe ser 0 por regularidad: **toda la masa es energía del campo**.

### 4.3 Suavidad en las uniones

Se calculan límites laterales exactos de `F^k d^kL/dF^k` (tabla en `A2_uniones_suavidad.csv`).

| Perfil | Unión exterior (F = F_α) | Unión con el núcleo |
|---|---|---|
| C2 | L es C² (salta F³L‴ = 810) | **L es solo C¹** (salta F²L″ = 2160(√2−1) ≈ 894.7) |
| C3 | ≥ C³ | C² |
| C4 | ≥ C³ | ≥ C³ |

Un Lagrangiano C¹ da ecuaciones bien definidas, pero `L_FF` discontinua implica que la "métrica efectiva" por la que se propagan las perturbaciones del campo salta. **Si se busca la versión NED, C3 o C4 son preferibles a C2.**

### 4.4 Condiciones de energía y fantasmas

- **`L ≥ 0` siempre** (analítico, ξ = 1: `L ∝ g·χ' + χ` con los tres factores ≥ 0). Por eso en Alpha **WEC ⇔ NEC ⇔ `L_F ≥ 0`**.
- Existe siempre una ventana con **`L_F < 0`**. En C2 Δ=1 es `F/F_α ∈ [1.4049, 1.5874]`, es decir `r/r_s ∈ [0.9146, 0.9430]`, pegada al núcleo. En NED, `L_F < 0` es la condición estándar de **fantasma** (perturbaciones con energía cinética negativa).
- La fracción radial con `L_F ≥ 0` coincide con la WEC fraction del Paso 15 en los 12 perfiles (diferencia < 10⁻⁸).
- `L` sobrepasa su valor del núcleo: `max L / L_núcleo` = 2.23 (C2 Δ1), 2.61 (C2 Δ2), 3.28 (C2 Δ4), 3.51 (C3 Δ4). Esta es la traducción a NED de la obstrucción del Paso 15: con ξ = 1, `L` tiene que subir por encima del valor del núcleo y luego bajar, y donde baja `L_F < 0`.

### 4.5 Límite de campo débil

Para `F < F_α`, `L(F) = 0` **idénticamente**. No hay ningún término `L ≈ F`. Consecuencias:

1. No puede ser el electromagnetismo ordinario (la luz obedece Maxwell).
2. En el exterior `L_F = 0`: el campo no tiene término cinético y no se propaga (sector degenerado o fuertemente acoplado). Lo mismo en el núcleo, donde `L` es constante.
3. Si se añade Maxwell (`L = F + L_α`), el exterior pasa a ser Reissner-Nordström: se pierde el "Schwarzschild exacto" de Alpha.

La versión eléctrica es todavía peor: con `L_F = 0`, el campo eléctrico `E = q/(r²L_F)` diverge. Solo la versión magnética es viable.

---

## 5. Paso A3: el activador `K_α` y la covariancia

**El problema** (el que señalamos al principio): Alpha activa la regularización con `K_Schw = 48M²/r⁶`, que **no es** un escalar de la métrica Alpha. La curvatura real `K_real` es constante en el núcleo (= 2K_α), llega a `3154·K_α` en la transición y no es monótona: el mismo `K_real` se alcanza en 4 radios distintos. Así que **ninguna teoría del tipo "función de la curvatura real" reproduce el activador**.

**En NED se resuelve:** `K_Schw/K_α = (F/F_α)^{3/2}` exactamente. El activador pasa a ser un umbral de un invariante del campo, plenamente covariante.

**Una sola teoría universal.** Si `K_α` es una constante de la naturaleza (la familia "de curvatura de disparo fija" de tu Paso 19), entonces:

- `L_núcleo = 12M/R³ = √(3K_α)`: **M desaparece del Lagrangiano**.
- Queda `F_α` como segunda constante universal.
- La misma `L(F)` genera toda la familia. Cada solución se etiqueta por su carga `q`, con `M = 0.242745885854·q^{3/2}` (unidades K_α = F_α = 1) y `48M²/R⁶ = K_α` exacto para todo `q`.
- Masa extremal: `M_c = (3/(4K_α))^{1/4}·L_c^{−3/2}`. Por debajo no hay horizonte (objeto regular sin horizonte); por encima hay dos horizontes. Coincide cualitativamente con lo que encontraste en el Paso 19.

**Comparación cuasi-topológica** (Bueno–Cano–Hennigar 2024, solo en D ≥ 5). Allí `ψ = (1−f)/r²` es función de `p = m/r^{D−1}` mediante `h(ψ) = p`. Alpha tiene **exactamente esa estructura**, cosa que me parece lo más interesante de este estudio. Pero hace falta que `ψ(p)` sea invertible, y en Alpha:

- `ψ` es constante en todo el núcleo, así que `h` no es una función (el núcleo de Sitter se alcanza a distancia finita y no de forma asintótica);
- `ψ(p)` no es monótona en el 51 % de la transición (`y ∈ [0.9146, 0.9722]`, justo donde la densidad local supera la media).

Haría falta un núcleo asintótico y una transición monótona, y además D ≥ 5 (en 4D no hay densidades cuasi-topológicas no triviales).

---

## 6. Paso A4: campo escalar (resultado negativo)

Para `ds² = −A dt² + dr²/B + r²dΩ²` se cumple `G^t_t − G^r_r = −(B/r)(A'/A − B'/B)`. En Alpha `A = B`, así que `T^t_t = T^r_r`. Para cualquier escalar `P(X,φ)` estático, `T^t_t − T^r_r = −P_X·B·φ'²`. Por tanto `φ' = 0` o `P_X = 0`, y entonces `T^μ_ν = P·δ^μ_ν` con `P` constante por conservación. Eso es solo una constante cosmológica: **no puede generar la transición**.

Las salidas conocidas cambian el modelo: otra función de área `r(u)²` (Bronnikov–Fabris), escalares con dependencia temporal, Horndeski, o escalar + NED.

---

## 7. Valoración honesta

**Lo que sí se ha conseguido**

1. Una acción covariante explícita, en forma cerrada, cuya solución es **exactamente** Alpha V2 (los 12 perfiles), verificada simbólica y numéricamente en ambos sentidos.
2. El activador "curvatura de Schwarzschild" deja de ser un problema de covariancia: es un umbral de un invariante del campo.
3. Con `K_α` universal, una sola teoría describe toda la familia y predice la masa extremal `M_c(K_α)`.
4. Una reproducción independiente, con 8 cifras, de las condiciones de energía publicadas en el Paso 15.

**Lo que no funciona o no se puede afirmar**

1. **Que exista no prueba que sea fundamental.** Cualquier métrica con `g_tt·g_rr = −1` admite un `L(F)` magnético (resultado de Bronnikov). Esto da a Alpha una realización lagrangiana consistente, no evidencia física.
2. **No hay límite de Maxwell.** Es un sector oscuro magnético cuyo origen no se explica, con una carga monopolar `q`.
3. **Hay una ventana fantasma (`L_F < 0`)**, inevitable con ξ = 1, y regiones sin dinámica (`L_F = 0`).
4. `L(F)` está definido a trozos y es solo C¹ para el perfil C2.
5. M no es independiente: `M ∝ q^{3/2}`.
6. No se ha estudiado la estabilidad dinámica de estas soluciones dentro de la teoría NED.

**Cómo debería decirse en un preprint** (cuando decidas): *"la métrica Alpha admite una realización exacta como solución de Einstein acoplado a una electrodinámica no lineal magnética, en la que el umbral de curvatura se traduce en un umbral covariante del invariante F. La teoría resultante carece de límite de Maxwell y presenta una ventana con L_F < 0."* No: *"Alpha se deriva de una acción fundamental"*.

---

## 8. Siguientes pasos que propondría

1. **Invertir el diseño: elegir primero un `L(F)` sano y deducir la métrica.** Por ejemplo, `L = √(3K_α)·S(F/F_α)` con `S` monótona (sin fantasmas), C^∞ e idénticamente 0 por debajo de 1 (tipo `exp(−1/(u−1))`). Se conserva el exterior Schwarzschild exacto y el núcleo de Sitter, y la NEC se cumple en todas partes. Equivale a un Alpha con ξ efectivo > 1, que es justo lo que pide el teorema del Paso 15. Es el paso natural siguiente y es barato de programar.
2. Una variante cuasi-topológica en D ≥ 5 con núcleo asintótico, como objeto de comparación.
3. Estabilidad lineal de las perturbaciones del campo NED (métrica efectiva de Novello) en la versión sana del punto 1.

## Referencias principales (para comprobar)

- E. Ayón-Beato, A. García, *Phys. Rev. Lett.* 80, 5056 (1998); *Phys. Lett. B* 493, 149 (2000).
- K. A. Bronnikov, *Phys. Rev. D* 63, 044005 (2001): NED, versión magnética, no-go eléctrico.
- Z.-Y. Fan, X. Wang, *Phys. Rev. D* 94, 124027 (2016): reconstrucción general `L = 4m'/r²`.
- K. A. Bronnikov, J. C. Fabris, *Phys. Rev. Lett.* 96, 251101 (2006): agujeros negros regulares con escalares.
- P. Bueno, P. A. Cano, R. A. Hennigar, "Regular black holes from pure gravity", arXiv:2403.04827 (2024).

*Las referencias están citadas de memoria; conviene verificarlas antes de usarlas en el preprint (Paso 21).*
