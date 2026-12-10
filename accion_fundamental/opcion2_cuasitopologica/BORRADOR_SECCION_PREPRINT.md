# Borrador para el preprint revisado (Paso 22): Alpha como solución de vacío de una gravedad cuasi-topológica

**Fecha:** 10 de diciembre de 2026
**Decisión de Antonio:** opción 2 con el perfil más parecido a V2, es decir **QT-Alpha** (`q = 4`, `ξ = ξ_min + 0.02`, mismo `χ_n` y mismo Δ que V2).
**Estado:** borrador. No se ha tocado el preprint ni nada de `V2/`. Los números salen de `resultados_Q4/Q4_tablas_V2_vs_QT.csv`, que reproduce primero los valores publicados de V2 (pasos 12, 16, 17 y 19) con el mismo código, como control.

El texto está en castellano. Si el preprint revisado va en inglés, lo traduzco cuando esté cerrada la redacción.

---

## Propuesta de sección: "Realización lagrangiana: gravedad cuasi-topológica en cuatro dimensiones"

### 1. Marco

Consideramos la familia de teorías de gravedad pura

```
S = (1/16πG) ∫ d⁴x √(−g) [ R + Σ_{n≥2} α_n Z_n ],
```

donde `Z_n` son densidades cuasi-topológicas de orden `n` en la curvatura [Bueno, Cano y Hennigar 2024; Bueno, Cano, Hennigar y Murcia 2025; Borissova y Carballo-Rubio 2026]. En simetría esférica las ecuaciones de campo son de segundo orden, se cumple un teorema de Birkhoff y toda la teoría queda codificada en una función característica `h(ψ)`:

```
ds² = −f dt² + dr²/f + r² dΩ²,      ψ ≡ (1 − f)/r² = R^{θφ}{}_{θφ},      r³ h(ψ) = 2GM.
```

La condición `g_tt g_rr = −1`, que en V2 era una elección, la impone aquí la ecuación de campo. `M` es la masa ADM y entra como constante de integración. Schwarzschild corresponde a `h(ψ) = ψ`; Hayward, a `h = ψ/(1 − αψ)`.

### 2. Alpha en este marco

Con `K_α` fijo, el `ψ` de Alpha depende de `r` y `M` solo a través de `p = 2GM/r³`, el `ψ` de Schwarzschild. Alpha es, por tanto, solución de una teoría de esta clase siempre que `p ↦ ψ` sea invertible, con `h` como función inversa. Tres consecuencias se siguen directamente de `r³h(ψ) = 2GM`:

1. **El núcleo de Sitter solo puede ser asintótico.** `ψ' = −3h/(r h') < 0` en todo `r > 0`, así que `ψ` no puede ser constante en un intervalo. La V2 original, con núcleo exacto a radio finito y una transición en la que `ψ(p)` no es monótona, no es solución de ninguna teoría cuasi-topológica.
2. **El núcleo es más denso que el umbral.** Con exterior exacto, `ψ = ψ_α` en el umbral y `ψ` crece estrictamente hacia dentro, luego `ψ_núcleo = ξ ψ_α` con `ξ > 1`.
3. **Exterior exacto implica `h` no analítica.** `h(ψ) = ψ` para `ψ ≤ ψ_α` es compatible con una regularización solo si `h` no es analítica. Esto es posible en la formulación de Borissova y Carballo-Rubio, en la que `h` es una función arbitraria.

El activador de curvatura se reinterpreta de forma covariante: sobre cualquier solución,

```
K_Schw(r) = 48 G²M²/r⁶ = 12 h(ψ)²,
```

de modo que la condición `K_Schw = K_α` es la condición local `h(R^{θφ}_{θφ}) = ψ_α ≡ √(K_α/12)` sobre un autovalor del tensor de Riemann.

### 3. El perfil QT-Alpha

Con `x = K_Schw/K_α`, `s = (x − 1)/Δ` y `ψ̂ = ψ/ψ_α`:

```
ψ̂(x) = (1 − χ_n(s)) √x + χ_n(s) Ψ_q(x),      Ψ_q(x) = ξ √x / (x^q + ξ^{2q} − 1)^{1/(2q)},
```

que solo se diferencia de V2 en que el valor constante del núcleo se sustituye por `Ψ_q`. `Ψ_q` es el núcleo de una teoría regular conocida (para `q = 1`, la de Bueno, Cano, Hennigar y Murcia), con

```
h_núcleo(u) = u [ (ξ^{2q} − 1) / (ξ^{2q} − u^{2q}) ]^{1/(2q)}.
```

`h` existe si y solo si `ξ > ξ_min(n, Δ, q)`. Tomamos `q = 4`, que minimiza `ξ_min`, y `ξ = ξ_min + 0.02`. La teoría resultante es relatividad general exacta por debajo del umbral, es `Cⁿ` como el smoothstep de V2 y tiene un polo en `ψ = ξψ_α`. El núcleo es de Sitter a efectos prácticos: `ξ − ψ̂ ∝ r²⁴`, con una desviación relativa del 0.3 % a `0.8 L_α`. `L_α` se fija como en V2, `L = L_c(1 + ε)^{−1/3}` con `ε = 10⁻⁴`.

### 4. Tabla para el texto (equal parameter, ε = 10⁻⁴)

| Perfil | ξ | L_α/r_s | r₋/r_s | r₊/r_s | anchura/r_s | \|κ₋\|/κ_S | K_max r_s⁴ | K(0) r_s⁴ |
|---|---|---|---|---|---|---|---|---|
| C2 Δ1 V2 | 1 | 1.02661 | 0.98978 | 0.99162 | 0.00185 | 0.0733 | 32332 | 20.5 |
| C2 Δ1 QT | 1.2707 | 1.04330 | 0.98524 | 0.98747 | 0.00223 | 0.0604 | 4332 | 30.1 |
| C2 Δ2 V2 | 1 | 1.04978 | 0.98296 | 0.98532 | 0.00235 | 0.0574 | 26257 | 17.9 |
| C2 Δ2 QT | 1.4629 | 1.08797 | 0.97776 | 0.98041 | 0.00265 | 0.0509 | 2516 | 31.0 |
| C2 Δ4 V2 | 1 | 1.08892 | 0.97399 | 0.97683 | 0.00284 | 0.0476 | 27699 | 14.4 |
| C2 Δ4 QT | 1.8077 | 1.16280 | 0.97192 | 0.97483 | 0.00290 | 0.0464 | 1893 | 31.7 |
| C3 Δ4 V2 | 1 | 1.09923 | 0.97752 | 0.98012 | 0.00260 | 0.0520 | 26483 | 13.6 |
| C3 Δ4 QT | 1.7835 | 1.16101 | 0.97482 | 0.97759 | 0.00277 | 0.0487 | 2174 | 31.2 |
| C2 Δ8 V2 | 1 | 1.14955 | 0.96429 | 0.96752 | 0.00322 | 0.0419 | 33548 | 10.4 |
| C2 Δ8 QT | 2.3618 | 1.26820 | 0.96858 | 0.97162 | 0.00304 | 0.0444 | 1636 | 32.2 |

Termodinámica condicional (10 M_⊙, área como entropía) y secuencias a `K_α` fijo (`K0 = 9.459355499449133×10⁻¹⁸ m⁻⁴`, el del Paso 19):

| Perfil | T (K) | T/T_S | S/S_S | F = (T/T_S)(S/S_S) | M_c/M_⊙ | M_T/M_c | T_max (K) | K_max/K0 |
|---|---|---|---|---|---|---|---|---|
| C2 Δ1 V2 | 4.394e-10 | 0.0712 | 0.9833 | 0.0700 | 10.924 | 1.0334 | 5.454e-9 | 3154 |
| C2 Δ1 QT | 3.649e-10 | 0.0591 | 0.9751 | 0.0577 | 10.663 | 1.0490 | 5.488e-9 | 466 |
| C2 Δ2 V2 | 3.451e-10 | 0.0559 | 0.9708 | 0.0543 | 10.564 | 1.0564 | 5.496e-9 | 2929 |
| C2 Δ2 QT | 3.070e-10 | 0.0498 | 0.9612 | 0.0478 | 10.013 | 1.0755 | 5.648e-9 | 348 |
| C2 Δ4 V2 | 2.865e-10 | 0.0464 | 0.9542 | 0.0443 | 10.000 | 1.0855 | 5.604e-9 | 3848 |
| C2 Δ4 QT | 2.801e-10 | 0.0454 | 0.9503 | 0.0431 | 9.062 | 1.0925 | 6.074e-9 | 390 |
| C3 Δ4 V2 | 3.124e-10 | 0.0506 | 0.9606 | 0.0486 | 9.860 | 1.0777 | 5.719e-9 | 3893 |
| C3 Δ4 QT | 2.940e-10 | 0.0477 | 0.9557 | 0.0455 | 9.083 | 1.0848 | 6.124e-9 | 444 |
| C2 Δ8 V2 | 2.523e-10 | 0.0409 | 0.9361 | 0.0383 | 9.219 | 1.1130 | 5.847e-9 | 6451 |
| C2 Δ8 QT | 2.679e-10 | 0.0434 | 0.9441 | 0.0410 | 7.956 | 1.1005 | 6.823e-9 | 567 |

**Qué se mantiene cualitativamente** (todo comprobado en Q4):

- El exterior es exactamente Schwarzschild y `L_α < 1.5 r_s` en todos los perfiles, así que la esfera de fotones en `1.5 r_s` y `b = 3√3 r_s/2` son exactamente las de Schwarzschild, sin anillos de luz adicionales fuera del horizonte externo (Paso 20).
- Dos horizontes, una región atrapada estrecha y escalado crítico de raíz cuadrada. Los exponentes de C2 Δ1 para la anchura, `κ₋` y `κ₊` son 0.500, 0.504 y 0.495 (V2: 0.500, 0.506 y 0.494).
- Gravedad superficial suprimida, temperatura que tiende a 0 en la extremalidad y un máximo de temperatura a `K_α` fijo (Paso 19).
- El déficit de la primera ley sencilla (`F ≪ 1`) persiste, con el mismo orden de magnitud.

**Qué cambia:**

- La curvatura máxima baja entre 6 y 20 veces (para C2 Δ1, de 3154 K_α a 466 K_α). La curvatura en el centro sube de `2K_α` a `2ξ²K_α`.
- Los horizontes se desplazan hacia dentro entre un 0.2 % y un 0.5 % para Δ ≤ 4. Para Δ = 8 se desplazan hacia fuera, hasta un 0.4 %.
- Con el mismo `K0`, la masa crítica baja entre un 2 % y un 14 %. Esto no tiene consecuencia física mientras `K0` no esté calibrado.
- Las fracciones de NEC y SEC efectivas en la transición suben (C2 Δ1: NEC del 75 % al 83 %), aunque en esta realización ya no describen materia.

### 5. Texto de alcance (para la sección de limitaciones)

*"La realización cuasi-topológica fija la teoría en el sector esféricamente simétrico, que es todo lo que usa este trabajo. La acción covariante completa con una h no analítica se apoya en la construcción no polinómica de Borissova y Carballo-Rubio, que no es única y contiene cocientes de invariantes de curvatura. No se ha estudiado la estabilidad frente a perturbaciones no esféricas ni la hiperbolicidad de las ecuaciones fuera de la simetría esférica, ni para estas teorías en general ni para este perfil. Una variante con h analítica, en la clase de Bueno, Cano, Hennigar y Murcia, evita la no analiticidad a cambio de un exterior que es Schwarzschild solo hasta correcciones de orden 10⁻¹¹ a 1.5 r_s. La realización mediante electrodinámica no lineal también existe, pero toda NED con núcleo de Sitter viola la causalidad de campo fuerte [Russo y Townsend 2024, 2026], por lo que no la adoptamos."*

### 6. Apéndice propuesto

- A.1 Ecuación reducida y teoremas (T-Q1 a T-Q5). Fuente: `paso_Q1_teoremas.py`.
- A.2 Definición de QT-Alpha, `ξ_min(n, Δ, q)` y las comprobaciones del perfil. Fuente: `paso_Q2_familia_qt.py`.
- A.3 Tablas completas de los 12 perfiles. Fuente: `resultados_Q4/Q4_tablas_V2_vs_QT.csv`.

### 7. Lo que falta para cerrar el Paso 22 con este perfil

1. Decidir si las tablas V2 se sustituyen por las de QT-Alpha o se presentan las dos. Mi sugerencia: QT-Alpha como modelo principal, y V2 citada como la construcción geométrica de partida.
2. Hecho (10/12): pasos 7, 8 y 9 y figuras en `paso_Q5_inflacion_escala_figuras.py`. Resultado: misma fase causal que V2, exponentes 0.500 (anchura), 0.504 (κ₋) y 1.000 (|f_min|) en los 12 perfiles, y γ₋ un 18 % menor que en V2 para C2 Δ1 (307 frente a 372 s⁻¹ a 10 M_⊙, ε = 10⁻⁴).
3. Integrar las figuras de `resultados_Q5/` en el manuscrito. Los scripts de V2 no se han tocado.
4. Traducir al inglés si hace falta.
