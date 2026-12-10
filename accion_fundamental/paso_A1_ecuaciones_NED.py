"""
COSMOGÉNESIS ALPHA - BÚSQUEDA DE ACCIÓN FUNDAMENTAL
PASO A1 - Ecuaciones de Einstein + electrodinámica no lineal (NED)
         deducidas desde cero con sympy.

OBJETIVO
--------
Antes de aplicar nada a Alpha, demostramos (sin copiar fórmulas de
artículos) la relación que se usa en la literatura de agujeros negros
regulares con NED (Ayón-Beato–García 1998-2000, Bronnikov 2001,
Fan–Wang 2016):

  Acción:   S = (1/16π) ∫ d^4x √(-g) [ R - L(F) ],     F = F_{μν} F^{μν}

  Ecuaciones de campo:
      G_μν = 2 ( L_F F_μα F_ν^α - (1/4) g_μν L )        (Einstein)
      ∇_μ ( L_F F^{μν} ) = 0                            (NED)

  Ansatz de monopolo magnético:  F_{θφ} = q sinθ   ->   F = 2 q² / r^4

Resultado que queremos comprobar:
      m'(r) = r² L(F) / 4                                (componente tt)
y que la componente θθ es consecuencia de la tt (identidad de Bianchi).

CONVENCIÓN: con L = F (Maxwell) la acción es la de Einstein-Maxwell en
unidades gaussianas y debe salir Reissner-Nordström magnético:
      f = 1 - 2M/r + q²/r².
Ese es el test 2.

Test 3: reconstrucción de Hayward (Fan-Wang) y vuelta atrás.

Test 4: relaciones entre el tensor efectivo y L(F):
      ρ = L/(16π),  p_r = -ρ,  p_t = (F L_F - L/2)/(8π)
      ->  ρ + p_t = F L_F/(8π)    (NEC tangencial  <=>  L_F >= 0)

Todo se imprime como PASS/FAIL. Ejecución: python paso_A1_ecuaciones_NED.py
"""
import sympy as sp

t, r, th, ph = sp.symbols("t r theta phi", real=True)
q, M, ell = sp.symbols("q M ell", positive=True)
coords = [t, r, th, ph]
m = sp.Function("m")(r)

checks = []


def check(label, cond):
    ok = bool(cond)
    checks.append((label, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {label}")


# ---------------------------------------------------------------------------
# 1. Geometría: tensor de Einstein de ds² = -f dt² + dr²/f + r² dΩ²
# ---------------------------------------------------------------------------
def einstein_mixed(f):
    """Devuelve G^μ_ν (matriz 4x4) para la métrica estática con g_tt g_rr = -1."""
    g = sp.diag(-f, 1 / f, r**2, r**2 * sp.sin(th) ** 2)
    ginv = g.inv()
    n = 4
    Gam = [[[sp.simplify(sum(ginv[a, d] * (sp.diff(g[d, b], coords[c]) + sp.diff(g[d, c], coords[b])
                                          - sp.diff(g[b, c], coords[d])) for d in range(n)) / 2)
             for c in range(n)] for b in range(n)] for a in range(n)]

    def Riem(a, b, c, d):  # R^a_{bcd}
        expr = sp.diff(Gam[a][b][d], coords[c]) - sp.diff(Gam[a][b][c], coords[d])
        expr += sum(Gam[a][c][e] * Gam[e][b][d] - Gam[a][d][e] * Gam[e][b][c] for e in range(n))
        return expr

    Ric = sp.zeros(n)
    for b in range(n):
        for d in range(n):
            Ric[b, d] = sp.simplify(sum(Riem(a, b, a, d) for a in range(n)))
    Rs = sp.simplify(sum(ginv[a, b] * Ric[a, b] for a in range(n) for b in range(n)))
    G = sp.simplify(ginv * Ric - sp.eye(n) * Rs / 2)   # G^μ_ν
    return g, ginv, G


f = 1 - 2 * m / r
g, ginv, G = einstein_mixed(f)
print("G^t_t   =", sp.simplify(G[0, 0]))
print("G^r_r   =", sp.simplify(G[1, 1]))
print("G^θ_θ   =", sp.simplify(G[2, 2]))
check("G^t_t = G^r_r = -2 m'/r^2", sp.simplify(G[0, 0] + 2 * sp.diff(m, r) / r**2) == 0
      and sp.simplify(G[1, 1] - G[0, 0]) == 0)
check("G^θ_θ = G^φ_φ = -m''/r", sp.simplify(G[2, 2] + sp.diff(m, r, 2) / r) == 0
      and sp.simplify(G[3, 3] - G[2, 2]) == 0)

# ---------------------------------------------------------------------------
# 2. Lado de materia: monopolo magnético y L(F) genérica
# ---------------------------------------------------------------------------
Fdn = sp.zeros(4)
Fdn[2, 3] = q * sp.sin(th)
Fdn[3, 2] = -q * sp.sin(th)
Fup = ginv * Fdn * ginv
Finv = sp.simplify(sum(Fdn[a, b] * Fup[a, b] for a in range(4) for b in range(4)))
print("F = F_{μν}F^{μν} =", Finv)
check("F = 2 q^2 / r^4", sp.simplify(Finv - 2 * q**2 / r**4) == 0)

# Ecuación NED: ∇_μ (L_F F^{μν}) = (1/√-g) ∂_μ(√-g L_F F^{μν}).
# L_F solo depende de r; F^{μν} solo tiene componentes θφ -> la divergencia
# solo contiene ∂_θ y ∂_φ.
LF_r = sp.Function("LF")(r)
sqrtg = r**2 * sp.sin(th)
div = [sp.simplify(sum(sp.diff(sqrtg * LF_r * Fup[mu, nu], coords[mu]) for mu in range(4)) / sqrtg)
       for nu in range(4)]
check("Ecuación NED ∇_μ(L_F F^{μν}) = 0 se cumple idénticamente (cualquier L)",
      all(sp.simplify(d) == 0 for d in div))

# RHS mixto: 2 ( L_F F^μ_α F_ν^α - δ^μ_ν L/4 )
Lsym, LFsym = sp.symbols("L L_F")
Fmix = ginv * Fdn             # F^μ_α
FF = sp.simplify(Fmix * ginv * Fdn.T)  # F^{μ}{}_{α} g^{αβ} F_{νβ}  (= F^μ_α F_ν^α)
RHS = sp.simplify(2 * (LFsym * FF - sp.eye(4) * Lsym / 4))
print("RHS^t_t =", RHS[0, 0], "   RHS^θ_θ =", sp.simplify(RHS[2, 2]))

# Componente tt: -2 m'/r² = -L/2  ->  m' = r² L / 4
check("Componente tt  ->  m'(r) = r^2 L / 4",
      sp.simplify(sp.solve(sp.Eq(G[0, 0], RHS[0, 0]), sp.diff(m, r))[0] - r**2 * Lsym / 4) == 0)
check("RHS^θ_θ = F L_F - L/2", sp.simplify(RHS[2, 2] - (Finv * LFsym - Lsym / 2)) == 0)

# Bianchi: si L=L(F(r)) y m' = r² L/4, la ecuación θθ se cumple sola.
Lfun = sp.Function("Lf")
Fr = 2 * q**2 / r**4
Fs = sp.symbols("F_s", positive=True)
mp = r**2 * Lfun(Fr) / 4
mpp = sp.diff(mp, r)
LF_expr = sp.Subs(sp.diff(Lfun(Fs), Fs), Fs, Fr).doit()
theta_eq = sp.simplify(-mpp / r - (Fr * LF_expr - Lfun(Fr) / 2))
check("La ecuación θθ es consecuencia de la tt (Bianchi)", sp.simplify(theta_eq) == 0)

# ---------------------------------------------------------------------------
# 3. Test Maxwell: L = F  ->  Reissner-Nordström magnético
# ---------------------------------------------------------------------------
C1 = sp.symbols("C1")
mRN = sp.integrate(r**2 * Fr / 4, r) + C1
fRN = sp.simplify(1 - 2 * mRN / r)
print("Maxwell L=F  ->  f(r) =", fRN, "   (con C1 = M)")
check("Maxwell reproduce Reissner-Nordström: f = 1 - 2M/r + q^2/r^2",
      sp.simplify(fRN.subs(C1, M) - (1 - 2 * M / r + q**2 / r**2)) == 0)

# ---------------------------------------------------------------------------
# 4. Test Hayward: m = M r^3/(r^3 + 2 M ell^2)  ->  L(F)  ->  vuelta a m(r)
# ---------------------------------------------------------------------------
mH = M * r**3 / (r**3 + 2 * M * ell**2)
L_of_r = sp.simplify(4 * sp.diff(mH, r) / r**2)
r_of_F = (2 * q**2 / Fs) ** sp.Rational(1, 4)
L_of_F = sp.simplify(L_of_r.subs(r, r_of_F))
print("Hayward  L(F) =", L_of_F)
back = sp.simplify(sp.integrate((r**2 * L_of_F.subs(Fs, Fr) / 4).subs(r, sp.Symbol("u", positive=True)),
                                (sp.Symbol("u", positive=True), 0, r)))
check("Hayward: integrar m' = r^2 L(F(r))/4 desde 0 devuelve m(r)", sp.simplify(back - mH) == 0)
# Límite de campo débil de Hayward: L ~ F^{3/2} (NO Maxwell): resultado conocido
lead = sp.limit(L_of_F / Fs ** sp.Rational(3, 2), Fs, 0)
print("Hayward: L(F)/F^{3/2} cuando F->0 =", sp.simplify(lead))
check("Hayward tampoco tiene límite de Maxwell (L/F -> 0 cuando F->0)",
      sp.limit(L_of_F / Fs, Fs, 0) == 0)

# ---------------------------------------------------------------------------
# 5. Tensor efectivo y condiciones de energía en lenguaje de L(F)
# ---------------------------------------------------------------------------
# T^μ_ν = RHS/(8π).  ρ = -T^t_t ; p_r = T^r_r ; p_t = T^θ_θ
rho = -RHS[0, 0] / (8 * sp.pi)
pr = RHS[1, 1] / (8 * sp.pi)
# RHS^θ_θ = F L_F - L/2 (comprobado arriba); lo escribimos con F como símbolo
pt = (Fs * LFsym - Lsym / 2) / (8 * sp.pi)
check("ρ = L/(16π)", sp.simplify(rho - Lsym / (16 * sp.pi)) == 0)
check("p_r = -ρ", sp.simplify(pr + rho) == 0)
check("ρ + p_t = F L_F / (8π)  (NEC tangencial <=> L_F >= 0)",
      sp.simplify(rho + pt - Fs * LFsym / (8 * sp.pi)) == 0)

# Relación con la notación del Paso 12 (r_s=1, M=1/2, m = μ/2):
#   ρ̂ = μ'/y²  ->  L = 4 m'/r² = 2 μ'/y² = 2 ρ̂
print()
print("Diccionario con V2 (r_s = 1):  L(F(y)) = 2 ρ̂(y) = 2 μ'(y)/y²")
print()
n_ok = sum(ok for _, ok in checks)
print(f"RESUMEN PASO A1: {n_ok}/{len(checks)} PASS")
