"""
COSMOGÉNESIS ALPHA - OPCIÓN 1: NED SANA
Módulo común: perfiles Alpha "sanos" (L_F >= 0 en todas partes).

IDEA (ver LEEME_OPCION1.md y paso_S1):

  En Einstein + NED magnética, m'(r) = r² L(F)/4 y F = 2q²/r⁴. Con
  w = (r/R)³ = x^{-1/2},  x = (F/F_α)^{3/2} = K_Schw/K_α,  m = M μ:

        L(F) = (12 M / R³) · dμ/dw                      (*)

  y L_F >= 0  <=>  dL/dr <= 0  <=>  μ es CÓNCAVA en w = (r/R)³.

  Así que basta con elegir un ℓ(x) monótono creciente y deducir la métrica:

        L(F) = (12 M ξ / R³) · ℓ(x),     dμ/dw = ξ ℓ(x(w)),   μ(0) = 0,

  con ξ fijado por la masa total μ(1) = 1:   ξ = 1 / ∫₀¹ ℓ(w⁻²) dw.

FAMILIA A  (núcleo de Sitter EXACTO, transición en x ∈ [1, 1+Δ], igual que V2):
      ℓ_A(x) = χ_n(s),  s = (x-1)/Δ   (el MISMO smoothstep C_n de V2,
                                       pero aplicado a L en vez de a μ)
FAMILIA B  (núcleo de Sitter ASINTÓTICO, L_F > 0 para todo F > F_α):
      ℓ_B(x) = exp(-a/(x-1))   para x > 1;  0 para x <= 1.
      Elección por defecto a = (Δ/2) ln 2  (ℓ_B = 1/2 en s = 1/2, como χ_n).

Ambas conservan EXACTAMENTE:
  * el activador covariante  x = K_Schw/K_α = (F/F_α)^{3/2}  (la transición
    empieza en F = F_α, es decir en r = R = L_α);
  * el exterior Schwarzschild exacto (L = 0 para F <= F_α).

Unidades: G = c = 1, r_s = 2M = 1, y = r/r_s, M = 1/2, R = L (= L_α/r_s).
L se fija como en V2 (paso15): L_c = max_z μ(z)/z,  L = L_c (1+ε)^{-1/3}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # para importar alpha_perfiles (V2)
from alpha_perfiles import PROFILES, chi_poly, s_s  # noqa: E402

_t = sp.symbols("t", positive=True)


# ----------------------------------------------------------------------
class PerfilNED:
    """Clase base: un perfil definido por ℓ(x) (0 para x<=1, ->1 en el núcleo)."""

    nombre = "base"

    # --- a definir en las subclases (vectorizadas, x > 1) -------------
    def ell_x(self, x):          # ℓ(x)
        raise NotImplementedError

    def dell_x(self, x):         # dℓ/dx
        raise NotImplementedError

    def d2ell_x(self, x):        # d²ℓ/dx²
        raise NotImplementedError

    # --- versiones seguras en todo x >= 0 -----------------------------
    def ell(self, x, k=0):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        out = np.zeros_like(x)
        m = x > 1.0
        fn = (self.ell_x, self.dell_x, self.d2ell_x)[k]
        if np.any(m):
            out[m] = fn(x[m])
        return out

    def sigma_w(self, w):
        """dμ/dw = ξ ℓ(x(w)),  x = w^-2."""
        w = np.atleast_1d(np.asarray(w, dtype=float))
        x = np.where(w > 0, 1.0 / np.maximum(w, 1e-300) ** 2, np.inf)
        return self.xi * self._ell_safe(x)

    def _ell_safe(self, x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        out = self.ell(np.where(np.isfinite(x), x, 1e300))
        out[~np.isfinite(x)] = 1.0
        return out

    # --- normalización y μ(w) ------------------------------------------
    def _integral_ell(self, w0, w1):
        """∫_{w0}^{w1} ℓ(w⁻²) dw (sin ξ)."""
        f = lambda w: float(self._ell_safe(np.array([1.0 / w**2 if w > 0 else np.inf]))[0])
        pts = [p for p in self._breakpoints_w() if w0 < p < w1]
        val, _ = quad(f, w0, w1, points=pts or None, epsabs=1e-15, epsrel=1e-13, limit=400)
        return val

    def _breakpoints_w(self):
        return []

    def _normalizar(self):
        self.xi = 1.0 / self._integral_ell(0.0, 1.0)

    def _tabla(self, npan=2000, ngl=20):
        """Tabla acumulada de ∫_0^w ℓ dw con Gauss-Legendre por paneles (rápida)."""
        if getattr(self, "_tab", None) is None:
            xg, wg = np.polynomial.legendre.leggauss(ngl)
            nodes = np.linspace(0.0, 1.0, npan + 1)
            a, b = nodes[:-1, None], nodes[1:, None]
            pts = 0.5 * (b - a) * xg + 0.5 * (b + a)
            vals = self._ell_safe(1.0 / pts.ravel() ** 2).reshape(pts.shape)
            panel = 0.5 * (b - a)[:, 0] * (vals @ wg)
            self._tab = (nodes, np.concatenate([[0.0], np.cumsum(panel)]), xg, wg)
        return self._tab

    def mu_w(self, w):
        """μ(w) = ξ ∫_0^w ℓ dw  con la tabla Gauss-Legendre (vectorizado).
        Debe ir después de _normalizar(); se contrasta con mu_w_cuadratura en S2."""
        nodes, cum, xg, wg = self._tabla()
        w = np.atleast_1d(np.asarray(w, dtype=float))
        wc = np.clip(w, 0.0, 1.0)
        k = np.minimum((wc * (len(nodes) - 1)).astype(int), len(nodes) - 2)
        a = nodes[k]
        pts = 0.5 * (wc - a)[:, None] * xg + 0.5 * (wc + a)[:, None]
        part = 0.5 * (wc - a) * (self._ell_safe(1.0 / np.maximum(pts.ravel(), 1e-300) ** 2)
                                 .reshape(pts.shape) @ wg)
        out = self.xi * (cum[k] + part)
        out[w >= 1.0] = 1.0
        out[w <= 0.0] = 0.0
        return out

    def mu_w_cuadratura(self, w):
        """μ(w) por cuadratura adaptativa (válido para cualquier familia; lento)."""
        w = np.atleast_1d(np.asarray(w, dtype=float))
        out = np.empty_like(w)
        for i, wi in enumerate(w):
            if wi >= 1.0:
                out[i] = 1.0
            elif wi <= 0.0:
                out[i] = 0.0
            else:
                out[i] = 1.0 - self.xi * self._integral_ell(wi, 1.0)
        return out

    # --- fijar L como en V2 --------------------------------------------
    def _fijar_L(self, epsilon):
        self.epsilon = float(epsilon)
        C = lambda z: float(self.mu_w(np.array([z**3]))[0]) / z
        zz = np.linspace(0.3, 1.0, 141)
        cc = np.array([C(z) for z in zz])
        i = int(np.argmax(cc))
        res = minimize_scalar(lambda z: -C(z), bounds=(zz[max(i - 1, 0)], zz[min(i + 1, len(zz) - 1)]),
                              method="bounded", options={"xatol": 1e-13})
        self.z_crit = float(res.x)
        self.L_c = float(-res.fun)
        self.L = self.L_c * (1.0 + self.epsilon) ** (-1.0 / 3.0)

    # --- métrica en y ----------------------------------------------------
    def mu(self, y):
        y = np.atleast_1d(np.asarray(y, dtype=float))
        return self.mu_w((y / self.L) ** 3)

    def dmu(self, y):
        """dμ/dy = ξ ℓ(x) · 3y²/L³."""
        y = np.atleast_1d(np.asarray(y, dtype=float))
        return self.sigma_w((y / self.L) ** 3) * 3 * y**2 / self.L**3

    def d2mu(self, y):
        y = np.atleast_1d(np.asarray(y, dtype=float))
        x = (self.L / y) ** 6
        lx = self._ell_safe(x)
        dlx = self.ell(x, 1)
        # dx/dy = -6x/y
        return self.xi * (dlx * (-6 * x / y) * 3 * y**2 / self.L**3 + lx * 6 * y / self.L**3)

    def f(self, y):
        y = np.atleast_1d(np.asarray(y, dtype=float))
        return 1.0 - self.mu(y) / y

    def kretschmann(self, y):
        """K = f''² + 4 f'²/r² + 4(1-f)²/r⁴  (r_s = 1)."""
        y = np.atleast_1d(np.asarray(y, dtype=float))
        mu, d1, d2 = self.mu(y), self.dmu(y), self.d2mu(y)
        fp = -d1 / y + mu / y**2
        fpp = -d2 / y + 2 * d1 / y**2 - 2 * mu / y**3
        return fpp**2 + 4 * fp**2 / y**2 + 4 * (mu / y) ** 2 / y**4

    def horizontes(self):
        """Raíces de f en (0, ∞): (y_-, y_+)."""
        yy = np.linspace(1e-3, 1.5, 6001)
        fv = self.f(yy)
        roots = [brentq(lambda t: float(self.f(np.array([t]))[0]), a, b, xtol=1e-14)
                 for a, b, fa, fb in zip(yy[:-1], yy[1:], fv[:-1], fv[1:]) if fa * fb < 0]
        return roots

    # --- Lagrangiano en la variable u = F/F_α --------------------------
    #   ℓ(u) con x = u^{3/2}. Derivadas logarítmicas:
    #   u ℓ_u   = (3/2) x ℓ_x
    #   u² ℓ_uu = (9/4)(x ℓ_x + x² ℓ_xx) - (3/2) x ℓ_x
    def ell_u(self, u, k=0):
        u = np.atleast_1d(np.asarray(u, dtype=float))
        x = u ** 1.5
        l0, l1, l2 = self.ell(x), self.ell(x, 1), self.ell(x, 2)
        if k == 0:
            return l0
        if k == 1:
            return 1.5 * x * l1
        if k == 2:
            return 2.25 * (x * l1 + x**2 * l2) - 1.5 * x * l1
        raise ValueError

    def hiperbolicidad(self, u):
        """u(ℓ_u + 2uℓ_uu) ∝ F(L_F + 2F L_FF) = 3xℓ_x + (9/2)x²ℓ_xx."""
        x = np.atleast_1d(np.asarray(u, dtype=float)) ** 1.5
        return 3 * x * self.ell(x, 1) + 4.5 * x**2 * self.ell(x, 2)

    def L_de_F_normal(self, u):
        """L(F) en unidades r_s=1 (M=1/2):  L = 6 ξ ℓ / L³."""
        return 6 * self.xi * self.ell_u(u) / self.L**3


# ----------------------------------------------------------------------
class PerfilSanoA(PerfilNED):
    """Familia A: ℓ = χ_n((x-1)/Δ), núcleo de Sitter exacto para x >= 1+Δ."""

    def __init__(self, n=2, Delta=1.0, epsilon=1e-4):
        self.n, self.Delta = n, float(Delta)
        self.nombre = f"A_C{n}_D{Delta:g}"
        self.x_in = 1.0 + self.Delta
        self.w_in = self.x_in ** -0.5
        self.u_in = self.x_in ** (2.0 / 3.0)
        chi = chi_poly(n)
        # Formas FACTORIZADAS (evitan cancelaciones cerca de s = 0 y s = 1, ver
        # la nota numérica de alpha_lagrangiano.py):
        #   χ'(s) = A s^n (1-s)^n,  χ''(s) = A n s^{n-1}(1-s)^{n-1}(1-2s),
        #   χ(s) = 1 - χ(1-s)  (simetría)  para s > 1/2.
        A = sp.factorial(2 * n + 1) / sp.factorial(n) ** 2
        assert sp.expand(sp.diff(chi, s_s) - A * s_s**n * (1 - s_s) ** n) == 0
        assert sp.expand(chi.subs(s_s, 1 - s_s) - (1 - chi)) == 0
        A, nn = float(A), n
        chi0 = sp.lambdify(s_s, chi, "numpy")
        self._chi = [
            lambda s: np.where(s <= 0.5, chi0(np.minimum(s, 0.5)), 1.0 - chi0(1.0 - np.maximum(s, 0.5))),
            lambda s: A * s**nn * (1 - s) ** nn,
            lambda s: A * nn * s ** (nn - 1) * (1 - s) ** (nn - 1) * (1 - 2 * s),
        ]
        # Integral exacta  I(s) = (Δ/2) ∫_0^s χ(t)(1+Δt)^{-3/2} dt   (= ∫_{w(s)}^1 ℓ dw)
        D = sp.nsimplify(self.Delta)
        Is = sp.integrate(chi.subs(s_s, _t) * (1 + D * _t) ** sp.Rational(-3, 2) * D / 2, (_t, 0, s_s))
        Is = sp.simplify(Is)
        self._I_sym = Is
        self._I = sp.lambdify(s_s, Is, "numpy")
        I1 = sp.nsimplify(Is.subs(s_s, 1))
        self.xi_exacto = sp.simplify(1 / (sp.sqrt(1 / (1 + D)) + I1))
        self.xi = float(self.xi_exacto)
        self._fijar_L(epsilon)
        self.y_in = self.L * self.w_in ** (1.0 / 3.0)

    def _breakpoints_w(self):
        return [self.w_in]

    def ell_x(self, x):
        s = np.clip((x - 1.0) / self.Delta, 0.0, 1.0)
        return self._chi[0](s)

    def dell_x(self, x):
        s = (x - 1.0) / self.Delta
        out = np.where((s > 0) & (s < 1), self._chi[1](np.clip(s, 0, 1)) / self.Delta, 0.0)
        return out

    def d2ell_x(self, x):
        s = (x - 1.0) / self.Delta
        return np.where((s > 0) & (s < 1), self._chi[2](np.clip(s, 0, 1)) / self.Delta**2, 0.0)

    def mu_w(self, w):
        """Forma cerrada: núcleo ξw; transición 1 - ξ I(s); exterior 1."""
        w = np.atleast_1d(np.asarray(w, dtype=float))
        out = np.ones_like(w)
        core = w <= self.w_in
        mid = (w > self.w_in) & (w < 1.0)
        out[core] = self.xi * w[core]
        s = (1.0 / w[mid] ** 2 - 1.0) / self.Delta
        out[mid] = 1.0 - self.xi * self._I(s)
        return out



# ----------------------------------------------------------------------
class PerfilSanoB(PerfilNED):
    """Familia B: ℓ = exp(-a/(x-1)); L_F > 0 para todo F > F_α."""

    def __init__(self, a=None, Delta=1.0, epsilon=1e-4):
        self.Delta = float(Delta)
        self.a = float(a) if a is not None else 0.5 * self.Delta * np.log(2.0)
        self.nombre = f"B_a{self.a:.4g}"
        self._normalizar()
        self._fijar_L(epsilon)

    def ell_x(self, x):
        return np.exp(-self.a / (x - 1.0))

    def dell_x(self, x):
        return self.a / (x - 1.0) ** 2 * np.exp(-self.a / (x - 1.0))

    def d2ell_x(self, x):
        d = x - 1.0
        return np.exp(-self.a / d) * (self.a**2 / d**4 - 2 * self.a / d**3)


if __name__ == "__main__":
    for p in (PerfilSanoA(2, 1.0), PerfilSanoA(4, 1.0), PerfilSanoB(Delta=1.0)):
        print(f"{p.nombre:12s} ξ = {p.xi:.12f}   L = {p.L:.12f}   horizontes = {p.horizontes()}")
