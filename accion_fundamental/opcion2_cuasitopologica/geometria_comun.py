"""
Geometría común a los pasos Q4 y Q5: f(y) = 1 - C(z)/L con z = y/L y C(z) = z²·ψ̂(z^-6).
  FormaV2:   ψ̂ de V2 (ξ = 1, núcleo dS exacto).
  Geometria: horizontes, gravedades superficiales, curvatura y anillos de luz para cualquier
             forma ψ̂(x) (V2 o PerfilQT) y cualquier L (ε).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import brentq, minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from alpha_qt import _x  # noqa: E402
from alpha_perfiles import PROFILES  # noqa: E402


# ---------------------------------------------------------------- formas C(z)
class FormaV2:
    """ψ̂(x) de V2 (ξ = 1) con derivadas exactas."""

    def __init__(self, n, Delta):
        self.n, self.Delta, self.xi, self.nombre = n, float(Delta), 1.0, f"V2_C{n}_D{Delta:g}"
        s = (_x - 1) / sp.nsimplify(Delta)
        chi = sum(sp.Integer(c) * s**i for i, c in enumerate(PROFILES[n]))
        e = (1 - chi) * sp.sqrt(_x) + chi
        self._w = [sp.lambdify(_x, sp.diff(e, _x, j), "numpy") for j in range(3)]

    def psi_hat_x(self, x, j=0):
        x = np.atleast_1d(np.asarray(x, float))
        out = np.zeros_like(x)
        ext, core = x <= 1, x >= 1 + self.Delta
        win = ~(ext | core)
        out[ext] = [np.sqrt(x[ext]), 0.5 / np.sqrt(x[ext]), -0.25 * x[ext]**-1.5][j]
        if np.any(win):
            out[win] = self._w[j](x[win])
        out[core] = 1.0 if j == 0 else 0.0
        return out


class Geometria:
    """f(y) = 1 - C(z)/L para una forma ψ̂(x) y un L dado."""

    def __init__(self, forma):
        self.F = forma
        zz = np.linspace(0.3, 1.2, 9001)
        i = int(np.argmax(self.C(zz)))
        r = minimize_scalar(lambda t: -self.C(np.array([t]))[0], bounds=(zz[i - 1], zz[i + 1]),
                            method="bounded", options={"xatol": 1e-15})
        self.L_c = float(-r.fun)
        self.set_eps(1e-4)

    def C(self, z, j=0):
        z = np.asarray(z, float)
        x = z**-6.0
        u = [self.F.psi_hat_x(x, k) for k in range(j + 1)]
        if j == 0:
            return z**2 * u[0]
        if j == 1:
            return 2 * z * u[0] - 6 * z**-5 * u[1]
        u2 = self.F.psi_hat_x(x, 2)
        return 2 * u[0] + 18 * z**-6 * u[1] + 36 * z**-12 * u2

    def set_eps(self, eps):
        self.eps = eps
        self.L = self.L_c * (1 + eps) ** (-1 / 3)

    def f(self, y, j=0):
        y = np.asarray(y, float)
        z = y / self.L
        return (1 - self.C(z) / self.L) if j == 0 else -self.C(z, j) / self.L ** (1 + j)

    def K(self, y):
        y = np.asarray(y, float)
        f0, f1, f2 = self.f(y), self.f(y, 1), self.f(y, 2)
        return f2**2 + 4 * f1**2 / y**2 + 4 * (1 - f0) ** 2 / y**4

    def horizontes(self):
        a, b = 0.5 * self.L, 1.6
        yy = np.linspace(a, b, 60001)
        ff = self.f(yy)
        idx = np.where(np.sign(ff[:-1]) != np.sign(ff[1:]))[0]
        return [brentq(lambda t: float(self.f(np.array([t]))[0]), yy[i], yy[i + 1], xtol=1e-15) for i in idx]

    def anillos_luz(self, y0, y1=3.0):
        """Raíces de g = y f' - 2 f en (y0, y1)."""
        yy = np.linspace(y0, y1, 200001)
        g = yy * self.f(yy, 1) - 2 * self.f(yy)
        idx = np.where(np.sign(g[:-1]) != np.sign(g[1:]))[0]
        return [brentq(lambda t: float(t * self.f(np.array([t]), 1)[0] - 2 * self.f(np.array([t]))[0]),
                       yy[i], yy[i + 1], xtol=1e-14) for i in idx]


