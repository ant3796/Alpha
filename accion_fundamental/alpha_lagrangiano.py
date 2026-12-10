"""
COSMOGÉNESIS ALPHA - BÚSQUEDA DE ACCIÓN FUNDAMENTAL
Módulo común: Lagrangiano NED reconstruido para Alpha.

    ℓ(u) = L(F) R³ / (12 M ξ),   u = F/F_α,   x = u^{3/2},   s = (x-1)/Δ

    L(F) = (24 M / R³) [ (x^{3/2} - ξ x) χ'(s)/Δ + (ξ/2) χ(s) ]

La deducción y todas las comprobaciones están en paso_A2_reconstruccion_LF_alpha.py
"""
from __future__ import annotations

import numpy as np
import sympy as sp

from alpha_perfiles import chi_poly, s_s

x = sp.symbols("x", positive=True)


def L_closed_x(n, Dl, xiv=1):
    """L(F) R³/(12 M ξ) en el tramo de transición, como función de x.
    (Normalizado para que valga 1 en el núcleo.)"""
    chi = chi_poly(n)
    sx = (x - 1) / Dl
    chip = sp.diff(chi, s_s).subs(s_s, sx)
    expr = 2 * ((x ** sp.Rational(3, 2) - xiv * x) * chip / Dl + sp.Rational(1, 2) * xiv * chi.subs(s_s, sx)) / xiv
    return sp.expand(expr)



class LagrangianoAlpha:
    """ℓ(u) = L R³/(12 M ξ) y sus derivadas logarítmicas u^k d^kℓ/du^k.

    NOTA NUMÉRICA (importante para revisar los datos):
    La fórmula expandida en potencias de u sufre cancelaciones catastróficas
    cerca de las uniones (allí L ~ s^{n+1} es diminuto y el ruido de redondeo
    puede cambiar su signo). Por eso aquí se trabaja en la variable s ∈ [0,1]
    con formas FACTORIZADAS:

        x = 1 + Δ s,   u = x^{2/3},   x^{3/2} - x = x Δ s / (√x + 1)
        g(s) = 2 (x^{3/2} - x)/Δ = 2 x s / (√x + 1)
        ℓ(s) = g χ'(s) + χ(s),          χ'(s) = A s^n (1-s)^n
        u dℓ/du = (3x / 2Δ) dℓ/ds
        dℓ/ds = A s^{n-1}(1-s)^{n-1} · h(s)
        h(s)  = (g' + 1) s (1-s) + n g (1 - 2s)

    El signo de L_F es exactamente el signo de h(s): sin cancelaciones.
    """

    def __init__(self, n, Dl):
        self.n, self.Dl = n, float(Dl)
        self.x_in = 1.0 + self.Dl
        self.u_in = self.x_in ** (2.0 / 3.0)
        s = sp.symbols("s", positive=True)
        D = sp.nsimplify(Dl)
        A = sp.factorial(2 * n + 1) / sp.factorial(n) ** 2
        xs = 1 + D * s
        g = 2 * xs * s / (sp.sqrt(xs) + 1)
        chip = A * s**n * (1 - s) ** n
        chi = chi_poly(n).subs(s_s, s)
        ell = g * chip + chi
        h = (sp.diff(g, s) + 1) * s * (1 - s) + n * g * (1 - 2 * s)
        # comprobación simbólica de la factorización
        assert sp.simplify(sp.diff(ell, s) - A * s ** (n - 1) * (1 - s) ** (n - 1) * h) == 0
        Du = lambda e: 3 * xs / (2 * D) * sp.diff(e, s)
        D1 = 3 * xs / (2 * D) * A * s ** (n - 1) * (1 - s) ** (n - 1) * h
        D2 = Du(D1) - D1                       # u² ℓ_uu = D_u(D_u ℓ) - D_u ℓ
        D3 = Du(D2) - 2 * D2 + 0 * s           # u³ ℓ_uuu = D_u(u²ℓ_uu) - 2 u²ℓ_uu
        self._s = s
        self.h = sp.lambdify(s, h, "numpy")
        self.D = [sp.lambdify(s, e, "numpy") for e in (ell, D1, D2, D3)]
        # versión en u (exacta, para los límites laterales en las uniones)
        u = sp.symbols("u", positive=True)
        ell_u = L_closed_x(n, D).subs(x, u ** sp.Rational(3, 2))
        self._u = u
        self.Dsym = [sp.simplify(u**k * sp.diff(ell_u, u, k)) for k in range(4)]

    def s_of_u(self, u):
        return (np.asarray(u, dtype=float) ** 1.5 - 1.0) / self.Dl

    def ell(self, u, k=0):
        u = np.asarray(u, dtype=float)
        out = np.zeros_like(u)
        core = u >= self.u_in
        mid = (u > 1.0) & ~core
        out[core] = 1.0 if k == 0 else 0.0
        if np.any(mid):
            out[mid] = self.D[k](self.s_of_u(u[mid]))
        return out

    def roots_h(self):
        """Raíces de h(s) en (0,1): fronteras exactas de la región L_F < 0."""
        from scipy.optimize import brentq
        ss = np.linspace(0.0, 1.0, 20001)
        hv = self.h(ss)
        roots = []
        for a, b, fa, fb in zip(ss[:-1], ss[1:], hv[:-1], hv[1:]):
            if fa == 0.0 and 0.0 < a < 1.0:
                roots.append(a)
            elif fa * fb < 0:
                roots.append(brentq(self.h, a, b, xtol=1e-15, rtol=1e-15))
        return [r_ for r_ in roots if 1e-12 < r_ < 1 - 1e-12]

    def junctions(self):
        """Límites laterales exactos en u=1 (exterior|transición) y u=u_in
        (transición|núcleo) de u^k ℓ^(k), k=0..3."""
        u = self._u
        rows = []
        for name, u0, outside in (("exterior/transición (F=F_α)", sp.Integer(1), [0, 0, 0, 0]),
                                  ("transición/núcleo (F=F_α(1+Δ)^{2/3})",
                                   (1 + sp.nsimplify(self.Dl)) ** sp.Rational(2, 3), [1, 0, 0, 0])):
            for k in range(4):
                inside = sp.nsimplify(sp.simplify(self.Dsym[k].subs(u, u0)))
                jump = sp.simplify(inside - outside[k])
                rows.append(dict(union=name, derivada=f"F^{k} d^{k}L/dF^{k} (normalizado)",
                                 lado_transicion=str(inside), lado_externo=str(outside[k]),
                                 salto=str(jump), salto_num=float(jump)))
        return rows


