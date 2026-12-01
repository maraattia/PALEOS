"""
Debye functions shared by the Debye thermal models (Wolf15, Sakai16, Miozzi20) and the Debye term of the shear modulus.

Every function takes x = Theta / T. The third Debye function D3(x) = (3 / x^3) int_0^x t^3 / (e^t - 1) dt is evaluated by 48-point Gauss-Legendre quadrature up to x = 100, accurate to about 1e-13, and as pi^4 / (5 x^3) beyond, where the neglected tail is below e^-100. The heat capacity and the entropy follow from D3 in closed form, so C_V = dE/dT and C_V = T dS/dT hold to rounding, and both reduce to the T^3 law at large x.
"""

import numpy as np

R_GAS = 8.314462618  # J/(mol K)
X_ASYMPTOTIC = 100.0

_GL_X, _GL_W = np.polynomial.legendre.leggauss(48)


def integral(x: float) -> float:
    """int_0^x t^3 / (e^t - 1) dt."""
    if x > X_ASYMPTOTIC:
        return np.pi**4 / 15.0
    t = 0.5 * x * (_GL_X + 1.0)
    return 0.5 * x * float(np.sum(_GL_W * t**3 / np.expm1(t)))


def d3(x: float) -> float:
    """Third Debye function D3(x), which tends to 1 at small x."""
    if x > X_ASYMPTOTIC:
        return np.pi**4 / (5.0 * x**3)
    return 3.0 * integral(x) / x**3


def thermal_energy(T: float, x: float, n: float) -> float:
    """Debye thermal energy 3 n R T D3(x) without the zero-point term [J/mol]."""
    return 3.0 * n * R_GAS * T * d3(x)


def heat_capacity(x: float, n: float) -> float:
    """Isochoric heat capacity 3 n R [4 D3(x) - 3 x / (e^x - 1)] [J/(mol K)]."""
    if x > X_ASYMPTOTIC:
        return 12.0 * np.pi**4 / 5.0 * n * R_GAS / x**3
    return 3.0 * n * R_GAS * (4.0 * d3(x) - 3.0 * x / np.expm1(x))


def entropy(x: float, n: float) -> float:
    """Entropy n R [4 D3(x) - 3 ln(1 - e^-x)] [J/(mol K)]."""
    return n * R_GAS * (4.0 * d3(x) - 3.0 * np.log1p(-np.exp(-x)))
