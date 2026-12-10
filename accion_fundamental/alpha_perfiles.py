"""
COSMOGÉNESIS ALPHA - BÚSQUEDA DE ACCIÓN FUNDAMENTAL
Módulo común: definición de la métrica Alpha V2 (perfiles C2/C3/C4).

Este módulo NO introduce física nueva. Solo reescribe, de forma
independiente y con sympy, la misma métrica que usan los Pasos 12-16 de V2:

    ds² = -f dt² + dr²/f + r² dΩ²,      f = 1 - 2 m(r)/r,   m = M μ(r)

Unidades: G = c = 1, r_s = 2M = 1  ->  y = r/r_s,  M = 1/2.

Definición de μ (igual que paso14/paso15):

    z  = y / L                     (L = L_alpha / r_s)
    x  = (L/y)^6 = z^-6            (= K_Schw(r) / K_alpha, el "activador")
    s  = (x - 1)/Delta             recortado a [0, 1]
    χ  = smoothstep polinómico de clase C_n en s
    μ  = 1 - χ(s) (1 - ξ x^{-1/2}) = (1-χ) + χ ξ z^3

    núcleo (s>=1, z <= z_in=(1+Delta)^(-1/6)) : μ = ξ z^3   (de Sitter)
    exterior (s<=0, z >= 1)                    : μ = 1       (Schwarzschild exacto)

L se fija como en paso15: L_c = max_z C(z), con C(z)=μ/z, y para la
distancia a la extremalidad epsilon: L = L_c (1+epsilon)^(-1/3).

Comprobación de regresión incluida: para C2, Delta=1, epsilon=1e-4 debe
salir L = 1.026614035046479 (valor del Paso 12).
"""
from __future__ import annotations

import numpy as np
import sympy as sp
from scipy.optimize import minimize_scalar

# Coeficientes del smoothstep χ(s) = sum c_i s^i (idénticos a paso15).
PROFILES = {
    2: (0, 0, 0, 10, -15, 6),
    3: (0, 0, 0, 0, 35, -84, 70, -20),
    4: (0, 0, 0, 0, 0, 126, -420, 540, -315, 70),
}

# Símbolos compartidos
y_s, x_s, s_s = sp.symbols("y x s", positive=True)


def chi_poly(n):
    """χ(s) como expresión sympy."""
    return sum(sp.Integer(c) * s_s**i for i, c in enumerate(PROFILES[n]))


class PerfilAlpha:
    """
    Un perfil Alpha concreto (clase n, anchura Delta, xi, epsilon).

    Atributos útiles:
        L      : L_alpha / r_s
        z_in   : borde interior de la transición en z
        y_in   : borde interior en y
        mu, dmu, d2mu, d3mu : funciones numpy de y (vectorizadas, a trozos)
    """

    def __init__(self, n=2, Delta=1.0, xi=1.0, epsilon=1e-4):
        self.n, self.Delta, self.xi, self.epsilon = n, float(Delta), float(xi), float(epsilon)
        self.name = f"C{n}_D{Delta:g}"
        self.z_in = (1.0 + self.Delta) ** (-1.0 / 6.0)
        self.chi = chi_poly(n)

        # --- tramo de transición en función de z (L se elimina: μ solo depende de z)
        z = sp.symbols("z", positive=True)
        xz = z ** (-6)
        sz = (xz - 1) / sp.nsimplify(self.Delta)
        mu_t_z = 1 - self.chi.subs(s_s, sz) * (1 - sp.nsimplify(self.xi) * z**3)
        self._z = z
        self._mu_t_z = mu_t_z
        C_t = sp.lambdify(z, mu_t_z / z, "numpy")

        # --- L crítico: máximo de C(z) en el intervalo (incluye núcleo y exterior)
        # En el núcleo C = ξ z^2 (creciente), en el exterior C = 1/z (decreciente):
        # el máximo está en la transición.
        res = minimize_scalar(lambda t: -C_t(t), bounds=(self.z_in, 1.0),
                              method="bounded", options={"xatol": 1e-14})
        # refinamiento: rejilla densa para no caer en un máximo local
        zz = np.linspace(self.z_in, 1.0, 200001)
        i = int(np.argmax(C_t(zz)))
        res2 = minimize_scalar(lambda t: -C_t(t),
                               bounds=(zz[max(i - 1, 0)], zz[min(i + 1, len(zz) - 1)]),
                               method="bounded", options={"xatol": 1e-15})
        best = res2 if -res2.fun >= -res.fun else res
        self.z_crit = float(best.x)
        self.L_c = float(-best.fun)
        self.L = self.L_c * (1.0 + self.epsilon) ** (-1.0 / 3.0)
        self.y_in = self.L * self.z_in

        # --- μ(y) y derivadas en el tramo de transición (expresión exacta en y)
        L = sp.Float(self.L, 30)
        mu_t_y = mu_t_z.subs(z, y_s / L)
        self.mu_t_y = mu_t_y
        self._t = [sp.lambdify(y_s, sp.diff(mu_t_y, y_s, k), "numpy") for k in range(4)]

    # ------------------------------------------------------------------
    def _piecewise(self, y, k):
        """k-ésima derivada de μ(y), k=0..3, por tramos."""
        y = np.asarray(y, dtype=float)
        out = np.empty_like(y)
        core = y <= self.y_in
        ext = y >= self.L
        mid = ~(core | ext)
        a = self.xi / self.L**3          # μ_core = a y^3
        core_vals = [a * y**3, 3 * a * y**2, 6 * a * y, 6 * a * np.ones_like(y)]
        out[core] = core_vals[k][core]
        out[ext] = 1.0 if k == 0 else 0.0
        if np.any(mid):
            out[mid] = self._t[k](y[mid])
        return out

    def mu(self, y):
        return self._piecewise(y, 0)

    def dmu(self, y):
        return self._piecewise(y, 1)

    def d2mu(self, y):
        return self._piecewise(y, 2)

    def d3mu(self, y):
        return self._piecewise(y, 3)

    def f(self, y):
        y = np.asarray(y, dtype=float)
        return 1.0 - self.mu(y) / y

    def rho_hat(self, y):
        """Densidad efectiva adimensional (convención paso12): ρ̂ = μ'/y²."""
        y = np.asarray(y, dtype=float)
        return self.dmu(y) / y**2


def regresion_paso12():
    """Comprueba que reproducimos la L del Paso 12 (C2, Delta=1, eps=1e-4)."""
    p = PerfilAlpha(2, 1.0, 1.0, 1e-4)
    ref = 1.026614035046479
    ok = abs(p.L - ref) < 1e-9
    return p, ref, ok


if __name__ == "__main__":
    p, ref, ok = regresion_paso12()
    print(f"L calculado = {p.L:.15f}   referencia Paso 12 = {ref:.15f}   ->  {'PASS' if ok else 'FAIL'}")
    print(f"y_in = {p.y_in:.15f}  (Paso 12: 0.9146091278477897)")
    print(f"f en exterior (y=2): {p.f(np.array([2.0]))[0]:.16f}  vs 1-1/2 = 0.5")
