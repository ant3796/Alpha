"""
COSMOGÉNESIS ALPHA - OPCIÓN 2: GRAVEDAD CUASI-TOPOLÓGICA (QT)
Módulo común: la familia QT-Alpha y su teoría h(ψ).

MARCO (Bueno-Cano-Hennigar 2024 en D>=5; Bueno-Cano-Hennigar-Murcia 2025 y
Borissova-Carballo-Rubio 2026 en D=4, versiones no polinómicas):

    S = (1/16πG) ∫ d^4x √-g [ R + Σ_n α_n Z_n ]

En simetría esférica toda la teoría se resume en una función h(ψ):

    ds² = -f dt² + dr²/f + r² dΩ²      (g_tt g_rr = -1 lo impone la teoría)
    ψ ≡ (1-f)/r² = R^{θφ}_{θφ}         (autovalor angular de Riemann)
    r³ h(ψ) = 2M                       (M = masa ADM, constante libre)

Schwarzschild: h = ψ.  Hayward: h = ψ/(1-αψ).  BCH-Murcia (2025): h = ψ/√(1-α²ψ²).

FAMILIA QT-ALPHA (este trabajo). Mismas variables que V2:
    p = 2M/r³ (ψ de Schwarzschild),  ψ_α = √(K_α/12),  p̂ = p/ψ_α,
    x = p̂² = K_Schw/K_α,  s = (x-1)/Δ  (recortado a [0,1]),  ψ̂ = ψ/ψ_α.

    V2:        ψ̂ = (1-χ_n(s))·√x + χ_n(s)·ξ                 (núcleo dS exacto, ξ=1)
    QT-Alpha:  ψ̂ = (1-χ_n(s))·√x + χ_n(s)·Ψ_q(x)
               Ψ_q(x) = ξ √x / (x^q + ξ^{2q} - 1)^{1/(2q)}    (núcleo dS asintótico)

Ψ_q es el núcleo de una teoría QT regular conocida (q=1: la de BCH-Murcia
2025, ec. 51), normalizada para valer 1 en el umbral:
    h_núcleo(u) = u · [(ξ^{2q}-1)/(ξ^{2q}-u^{2q})]^{1/(2q)}
Con ξ por encima de un mínimo ξ_min(n,Δ,q), ψ̂(x) es estrictamente creciente
y h = inversa existe (condición necesaria y suficiente para ser solución QT).

Unidades del proyecto: G = c = 1, r_s = 2M = 1, y = r/r_s, M = 1/2,
x = (L/y)^6 con L = L_α/r_s. L se fija como en V2:
L_c = max_z μ(z)/z = max_z z² ψ̂(z^-6),  L = L_c (1+ε)^(-1/3).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import brentq, minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from alpha_perfiles import PROFILES  # noqa: E402

_x = sp.symbols("x", positive=True)


def chi_np(n, s, d=0):
    c = np.array(PROFILES[n], float)
    s = np.clip(s, 0.0, 1.0)
    if d:
        c = np.polynomial.polynomial.polyder(c, d)
    return np.polynomial.polynomial.polyval(s, c)


def dpsi_dx(n, Delta, q, xi, x):
    """dψ̂/dx en la ventana (rápida, para buscar ξ_min)."""
    s = (x - 1) / Delta
    S = np.sqrt(x)
    B = x**q + xi**(2 * q) - 1
    P = xi * S / B**(1 / (2 * q))
    dP = P * (0.5 / x - 0.5 * x**(q - 1) / B)
    c, c1 = chi_np(n, s), np.where(s < 1, chi_np(n, s, 1), 0.0)
    return (1 - c) * 0.5 / S + c * dP + c1 * (P - S) / Delta


def xi_minimo(n, Delta, q):
    """Menor ξ con ψ̂(x) no decreciente en la ventana (en ξ_min, dψ̂/dx toca 0)."""
    x = np.linspace(1, 1 + Delta, 100001)
    g = lambda xi: np.min(dpsi_dx(n, Delta, q, xi, x) * x)
    return brentq(g, 1.0 + 1e-9, 20.0, xtol=1e-13)


class PerfilQT:
    """Perfil QT-Alpha (n, Δ, q) con ξ = ξ_min + margen (o ξ dado)."""

    def __init__(self, n=2, Delta=1.0, q=4, xi=None, margen=0.02, epsilon=1e-4):
        self.n, self.Delta, self.q, self.epsilon = int(n), float(Delta), int(q), float(epsilon)
        self.name = f"QT_C{n}_D{Delta:g}_q{q}"
        self.xi_min = xi_minimo(self.n, self.Delta, self.q)
        self.xi = float(xi) if xi is not None else self.xi_min + margen
        if self.xi <= self.xi_min:
            raise ValueError("ξ <= ξ_min: h(ψ) no sería una función")
        # expresiones exactas (sympy) por tramos en x
        n_, D_, q_, xi_ = self.n, sp.nsimplify(self.Delta), self.q, sp.Float(self.xi, 30)
        s = (_x - 1) / D_
        chi = sum(sp.Integer(c) * s**i for i, c in enumerate(PROFILES[n_]))
        Psi = xi_ * sp.sqrt(_x) / (_x**q_ + xi_**(2 * q_) - 1) ** sp.Rational(1, 2 * q_)
        self.Psi_expr = Psi
        self.win_expr = (1 - chi) * sp.sqrt(_x) + chi * Psi
        self._win = [sp.lambdify(_x, sp.diff(self.win_expr, _x, j), "numpy") for j in range(3)]
        self._core = [sp.lambdify(_x, sp.diff(Psi, _x, j), "numpy") for j in range(3)]
        self.u_borde = float(Psi.subs(_x, 1 + self.Delta))   # ψ̂ al final de la ventana
        self._fijar_L()

    # ---------- ψ̂(x) y derivadas ------------------------------------------
    def psi_hat_x(self, x, j=0):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        out = np.empty_like(x)
        ext, core = x <= 1.0, x >= 1.0 + self.Delta
        win = ~(ext | core)
        out[ext] = [np.sqrt(x[ext]), 0.5 / np.sqrt(x[ext]), -0.25 * x[ext]**-1.5][j]
        if np.any(win):
            out[win] = self._win[j](x[win])
        if np.any(core):
            xc = x[core]
            big = xc > 1e4           # forma asintótica (error relativo < x^-q)
            v = np.empty_like(xc)
            if np.any(~big):
                v[~big] = self._core[j](xc[~big])
            if np.any(big):
                xb, q, xi = xc[big], self.q, self.xi
                c = (xi**(2 * q) - 1) / (2 * q)
                v[big] = [xi * (1 - c / xb**q), xi * c * q / xb**(q + 1),
                          -xi * c * q * (q + 1) / xb**(q + 2)][j]
            out[core] = v
        return out

    def deficit_nucleo(self, x):
        """ξ - ψ̂(x) en el núcleo (x >= 1+Δ), en forma numéricamente estable."""
        x = np.asarray(x, dtype=float)
        q, xi = self.q, self.xi
        return -xi * np.expm1(-np.log1p((xi**(2 * q) - 1) / x**q) / (2 * q))

    # ---------- función característica h ----------------------------------
    def h_nucleo(self, u):
        q, xi = self.q, self.xi
        return u * ((xi**(2 * q) - 1) / (xi**(2 * q) - u**(2 * q))) ** (1 / (2 * q))

    def h(self, u):
        """ĥ(u) = p̂ tal que ψ̂(p̂²) = u. Exterior: u; núcleo: forma cerrada; ventana: inversión."""
        u = np.atleast_1d(np.asarray(u, dtype=float))
        out = np.empty_like(u)
        lo = u <= 1.0
        out[lo] = u[lo]
        core = u >= self.u_borde
        out[core] = self.h_nucleo(u[core])
        for i in np.where(~(lo | core))[0]:
            x = brentq(lambda t: self.psi_hat_x(t)[0] - u[i], 1.0, 1.0 + self.Delta, xtol=1e-15)
            out[i] = np.sqrt(x)
        return out

    # ---------- métrica -----------------------------------------------------
    def _C(self, z):
        return z**2 * self.psi_hat_x(z**-6.0)

    def _fijar_L(self):
        zz = np.linspace(0.3, 1.2, 9001)
        i = int(np.argmax(self._C(zz)))
        r = minimize_scalar(lambda t: -self._C(np.array([t]))[0],
                            bounds=(zz[max(i - 1, 0)], zz[min(i + 1, len(zz) - 1)]),
                            method="bounded", options={"xatol": 1e-15})
        self.z_crit, self.L_c = float(r.x), float(-r.fun)
        self.L = self.L_c * (1 + self.epsilon) ** (-1 / 3)
        self.psi_a = self.L ** -3.0
        self.y_in = self.L * (1 + self.Delta) ** (-1 / 6)

    def psi(self, y):
        y = np.asarray(y, dtype=float)
        x = (self.L / y) ** 6
        x1, x2 = -6 * x / y, 42 * x / y**2
        u0, u1, u2 = (self.psi_hat_x(x, j) for j in range(3))
        a = self.psi_a
        return a * u0, a * u1 * x1, a * (u2 * x1**2 + u1 * x2)

    def f_derivs(self, y):
        y = np.asarray(y, dtype=float)
        s, s1, s2 = self.psi(y)
        return 1 - y**2 * s, -2 * y * s - y**2 * s1, -2 * s - 4 * y * s1 - y**2 * s2

    def f(self, y):
        return self.f_derivs(y)[0]

    def mu(self, y):
        y = np.asarray(y, dtype=float)
        return y**3 * self.psi(y)[0]

    def rho_hat(self, y):
        s, s1, _ = self.psi(y)
        return 3 * s + np.asarray(y) * s1

    def kretschmann(self, y):
        y = np.asarray(y, dtype=float)
        f, f1, f2 = self.f_derivs(y)
        return f2**2 + 4 * f1**2 / y**2 + 4 * (1 - f)**2 / y**4

    @property
    def K_alpha(self):
        return 12.0 / self.L**6

    def horizontes(self):
        yy = np.linspace(0.3, 1.5, 120001)
        ff = self.f(yy)
        idx = np.where(np.sign(ff[:-1]) != np.sign(ff[1:]))[0]
        return [brentq(lambda t: self.f(np.array([t]))[0], yy[i], yy[i + 1], xtol=1e-14) for i in idx]

    def M_c(self):
        """Masa extremal en la teoría universal (K_α = 1): M_c = (3/4)^{1/4} L_c^{-3/2}."""
        return 0.75**0.25 * self.L_c**-1.5


class PerfilQTAnalitico(PerfilQT):
    """Variante 2b: h analítica (serie de potencias convergente), sin umbral duro.

        ĥ(u) = u · (1 - (u/ξ)^{2q})^{-1/(2q)}  = u + u^{2q+1}/(2q ξ^{2q}) + ...
        ψ̂(x) = ξ √x / (x^q + ξ^{2q})^{1/(2q)}

    Pertenece a la clase de Bueno-Cano-Hennigar-Murcia (2025): solo potencias
    ψ^{1+2qj}, sin término ψ² (Gauss-Bonnet es topológico en D=4), coeficientes
    positivos y radio de convergencia ξ -> su teorema de regularidad se aplica.
    El exterior ya no es Schwarzschild exacto: δψ/ψ ≈ -(p/ξψ_α)^{2q}/(2q).
    """

    def __init__(self, q=4, xi=1.27, epsilon=1e-4):
        self.n, self.Delta, self.q, self.epsilon = 0, 0.0, int(q), float(epsilon)
        self.name = f"QTan_q{q}"
        self.xi = self.xi_min = float(xi)
        q_, xi_ = self.q, sp.Float(self.xi, 30)
        Psi = xi_ * sp.sqrt(_x) / (_x**q_ + xi_**(2 * q_)) ** sp.Rational(1, 2 * q_)
        self.Psi_expr = Psi
        self._core = [sp.lambdify(_x, sp.diff(Psi, _x, j), "numpy") for j in range(3)]
        self.u_borde = 0.0
        self._fijar_L()

    def psi_hat_x(self, x, j=0):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        out = np.empty_like(x)
        big = x > 1e4
        if np.any(~big):
            out[~big] = self._core[j](x[~big])
        if np.any(big):
            xb, q, xi = x[big], self.q, self.xi
            c = xi**(2 * q) / (2 * q)
            out[big] = [xi * (1 - c / xb**q), xi * c * q / xb**(q + 1),
                        -xi * c * q * (q + 1) / xb**(q + 2)][j]
        return out

    def h(self, u):
        u = np.atleast_1d(np.asarray(u, dtype=float))
        return u * (1 - (u / self.xi) ** (2 * self.q)) ** (-1 / (2 * self.q))
