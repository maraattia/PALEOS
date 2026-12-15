"""
Unrelaxed (infinite-frequency) shear modulus of the iron and MgSiO3 phases.

This is the shear modulus of a Maxwell or Andrade body. In liquids the relaxed modulus is zero, and the unrelaxed one below is what a viscoelastic model needs. The MgSiO3 and liquid functions take the density of the PALEOS phase, so their modulus follows the PALEOS volume. Solid iron takes its reference modulus at the PALEOS pressure on the SLB 300 K isotherm and uses the density only in its thermal term. Every function returns Pa.

- MgSiO3 solids: finite-strain cold term and Debye thermal term of Stixrude & Lithgow-Bertelloni (2005, Eqs. 33, 41, 46, and 47), with the Stixrude & Lithgow-Bertelloni (2024) parameters of each phase (their own V0, K0, and K0') at the PALEOS volume.
- Solid iron: the Nadal & Le Poac (2003) model, softening toward the PALEOS melting curve (Anzellini et al. 2013), with its 0 K modulus set so that it returns the Stixrude & Lithgow-Bertelloni (2024) modulus on their 300 K isotherm. With f = 0.112 from Martorell et al. (2013), zeta = 0.0812 fits their ab initio hcp moduli at 360 GPa (Table S1) in homologous temperature T/T_m with an rms misfit of 17 GPa, so their strong softening above 0.96 T_m falls just below the PALEOS melting curve. At 360 GPa the model gives 547 and 292 GPa at 2000 and 5400 K, against 553 and 320 GPa. Below 300 K, where the Nadal & Le Poac form stays linear in T, the SLB Debye softening takes over, matching the alpha-Fe moduli of Rayne & Chandrasekhar (1961), with a smooth handover between 300 and 500 K.
- Liquid iron: 0.712 times the hcp cold-curve modulus at the liquid density plus 6.02 MPa/K, a fit to the infinite-frequency moduli of Xian et al. (2019, Table S2) over 9.5 to 13.3 g/cm3 and 4300 to 10000 K (rms 7.4 GPa).
- Liquid MgSiO3: the shear modulus of MgSiO3 glass at the same density, 31.94 GPa (rho / 3000 kg/m3)^1.904, a fit to the first-principles glass moduli of Ghosh et al. (2014, Table S2) over 3.0 to 7.0 g/cm3. The glass stands in for the unrelaxed melt (Dingwell & Webb 1989). Below 3.0 g/cm3 the modulus stays at its 3.0 g/cm3 value, which lies nearer the 41.1 GPa measured for the glass at ambient conditions (Sanchez-Valle & Bass 2010) than the extrapolated fit.

Above the density ranges of the liquid fits, the fits are extrapolated.
"""

from functools import lru_cache

import numpy as np

from . import debye

K_B = 1.380649e-23  # J/K
N_A = 6.02214076e23  # 1/mol
T_REF = 300.0  # K, reference temperature of the SLB thermal term
_T_HANDOVER = 500.0  # K, solid iron leaves the SLB thermal term for Nadal & Le Poac by here

_M_FE = 55.845e-3  # kg/mol
_M_MGSIO3 = (24.305 + 28.0855 + 3 * 15.9994) * 1e-3  # kg/mol

# HeFESTo parameter set 010123 (Stixrude & Lithgow-Bertelloni 2024), copied unmodified: V0 [m3/mol], K0 [Pa], K0', theta0 [K], gamma0, q0, G0 [Pa], G0', eta_S0, atoms per formula unit.
# The HeFESTo terms do not allow redistribution of modified values.
SLB = {
    'fea': (7.093e-06, 163.42114e9, 6.01732, 398.00486, 1.66729, 0.90658, 81.47e9, 1.9223, 5.96207, 1),
    'feg': (6.9883e-06, 165.0e9, 5.97, 285.19315, 1.84924, 1.02176, 91.0e9, 2.33869, 6.50014, 1),
    'fee': (6.7651e-06, 165.0e9, 4.97, 379.74281, 2.13092, 1.02253, 91.0e9, 2.24804, 5.20603, 1),
    'cen': (6.25e-05, 113.7599e9, 4.8061, 805.59286, 1.00921, 0.60142, 76.81031e9, 1.71384, 1.42387, 10),
    'en': (6.2676e-05, 107.07681e9, 7.02751, 812.21227, 0.78477, 3.43847, 76.8e9, 1.54596, 2.5045, 10),
    'mgc2': (6.076e-05, 116.02556e9, 6.23685, 824.44051, 1.12478, 0.20409, 87.92717e9, 1.84119, 2.14193, 10),
    'mgpv': (2.4445e-05, 250.56535e9, 4.13438, 892.95164, 1.54466, 0.83352, 172.9e9, 1.73254, 1.65233, 5),
    'mppv': (2.41108e-05, 247.74e9, 4.0, 931.02549, 1.64015, 1.76454, 166.64493e9, 1.98845, 1.43815, 5),
}  # fmt: skip

# Molar mass of each SLB formula unit [kg/mol]: Fe, Mg2Si2O6, and MgSiO3
FORMULA_MASS = {'fea': _M_FE, 'feg': _M_FE, 'fee': _M_FE, 'cen': 2 * _M_MGSIO3, 'en': 2 * _M_MGSIO3, 'mgc2': 2 * _M_MGSIO3, 'mgpv': _M_MGSIO3, 'mppv': _M_MGSIO3}

NP_F = 0.112  # Lindemann constant of Martorell et al. (2013)
NP_ZETA = 0.081188
_T_HAT_MAX = 0.999  # keeps the Nadal & Le Poac J finite up to the melting curve

LIQUID_FE = (0.712396, 6.02382e6)  # (c, b [Pa/K]) of c G_cold(rho) + b T
LIQUID_MGSIO3 = (31.9392e9, 1.90372)  # (a [Pa], n) of a (rho / 3000 kg/m3)^n



def _strain(key, rho):
    """Eulerian finite strain f and compression x = V0 / V of the SLB formula unit at density rho."""
    x = rho * SLB[key][0] / FORMULA_MASS[key]
    return 0.5 * (x ** (2.0 / 3.0) - 1.0), x


def _cold_coefficients(key):
    """G0 and the coefficients a, b of the finite-strain expansion G0 + a f + b f^2 (SLB 2005, Eq. 33)."""
    _, K0, Kp, _, _, _, G0, Gp, _, _ = SLB[key]
    return G0, 3.0 * K0 * Gp - 5.0 * G0, 6.0 * K0 * Gp - 24.0 * K0 - 14.0 * G0 + 4.5 * K0 * Kp


def _cold(key, f):
    """Third-order finite-strain shear modulus at strain f (SLB 2005, Eq. 33)."""
    G0, a, b = _cold_coefficients(key)
    return (1.0 + 2.0 * f) ** 2.5 * (G0 + a * f + b * f * f)


@lru_cache(maxsize=None)
def peak_strain(key):
    """
    Strain f beyond which the cold shear modulus of SLB phase `key` falls with compression, infinite if it never does.

    With b < 0 (mgpv, mppv, and cen), the third-order expansion peaks where 9 b f^2 + (7 a + 2 b) f + 5 G0 + a = 0 and turns negative further on, an artifact of the truncation far outside the fitted pressures.
    """
    G0, a, b = _cold_coefficients(key)
    if b >= 0:
        return np.inf
    return max(np.roots([9.0 * b, 7.0 * a + 2.0 * b, 5.0 * G0 + a]))


def _debye_energy(T, theta, n):
    """Debye thermal energy 9 n R T (T/theta)^3 int_0^(theta/T) t^3 / (e^t - 1) dt [J/mol]."""
    return debye.thermal_energy(T, theta / T, n)


def _debye_temperature(key, f):
    """SLB Debye temperature [K] and nu^2 at Eulerian strain f (SLB 2005, Eqs. 41 and 47). Both are NaN where nu^2 <= 0."""
    _, _, _, theta0, g0, q0, *_ = SLB[key]
    a1 = 6.0 * g0
    a2 = -12.0 * g0 + 36.0 * g0**2 - 18.0 * q0 * g0
    nu2 = 1.0 + a1 * f + 0.5 * a2 * f * f
    if not nu2 > 0:
        return np.nan, np.nan
    return theta0 * np.sqrt(nu2), nu2


def _slb_thermal_softening(key, f, rho, T):
    """eta_S [E_th(T) - E_th(300 K)] / V [Pa] of SLB phase `key` at strain f and density rho (SLB 2005, Eqs. 41, 46, and 47), NaN where nu^2 <= 0."""
    _, _, _, _, g0, q0, _, _, eta0, n = SLB[key]
    theta, nu2 = _debye_temperature(key, f)
    if not nu2 > 0:
        return np.nan
    a1 = 6.0 * g0
    a2 = -12.0 * g0 + 36.0 * g0**2 - 18.0 * q0 * g0
    gamma = (2.0 * f + 1.0) * (a1 + a2 * f) / (6.0 * nu2)
    eta_s = -gamma + (2.0 * f + 1.0) ** 2 * (g0 + eta0) / nu2
    V = FORMULA_MASS[key] / rho
    return eta_s * (_debye_energy(T, theta, n) - _debye_energy(T_REF, theta, n)) / V


def slb_shear_modulus(key, rho, T):
    """
    Shear modulus [Pa] of SLB phase `key` at density rho [kg/m3] and temperature T [K].

    G = G_cold(f) - eta_S [E_th(T) - E_th(300 K)] / V (SLB 2005, Eqs. 33, 41, 46, and 47), with the sign of eta_S of BurnMan (`eos/slb.py`), which corrects a typo in Eq. 46. NaN in three cases: beyond the peak strain of the cold term, where nu^2 <= 0 (outside the Debye temperature expansion), and where G <= 0 (no mechanically stable crystal).
    """
    f, x = _strain(key, rho)
    if f > peak_strain(key):
        return np.nan
    G = _cold(key, f) - _slb_thermal_softening(key, f, rho, T)
    return G if G > 0 else np.nan


def _isotherm_300(key, P):
    """Shear modulus [Pa] and density [kg/m3] on the 300 K isotherm of the SLB equation of state at pressure P [Pa]."""
    _, K0, Kp, *_ = SLB[key]
    lo, hi = 0.0, 2.0
    for _ in range(60):
        f = 0.5 * (lo + hi)
        if 3.0 * K0 * f * (1.0 + 2.0 * f) ** 2.5 * (1.0 + 1.5 * (Kp - 4.0) * f) < P:
            lo = f
        else:
            hi = f
    f = 0.5 * (lo + hi)
    return _cold(key, f), (1.0 + 2.0 * f) ** 1.5 * FORMULA_MASS[key] / SLB[key][0]


def _np_J(t):
    """Nadal & Le Poac J at homologous temperature t = T/T_m."""
    return 1.0 + np.exp(-(1.0 + 1.0 / NP_ZETA) / (1.0 + NP_ZETA / (1.0 - t)))


def solid_iron_shear_modulus(key, P, T, density):
    """
    Shear modulus [Pa] of solid iron phase `key` ('fea', 'feg', or 'fee') at pressure P [Pa] and temperature T [K], with density(T) the density [kg/m3] of the phase on this isobar.

    Nadal & Le Poac (2003), as written by Banerjee (2005, arXiv:cond-mat/0512466, Eqs. 10 and 11): G = [G0(P) (1 - T/T_m) + rho k_B T / (C m)] / J(T/T_m), with C = (6 pi^2)^(2/3) f^2 / 3, m the atomic mass, and T_m the PALEOS melting curve. The 0 K modulus G0(P) is set so that G equals the SLB modulus on its 300 K isotherm at 300 K, with the SLB density there. That form is linear in T at low T, while dG/dT must vanish at 0 K, and its slope at 300 K is too steep for alpha-Fe (-0.032 GPa/K at 1 bar, against -0.021 GPa/K from the single-crystal constants of Rayne & Chandrasekhar 1961). Below 300 K, G is therefore the 300 K value minus the SLB Debye softening eta_S [E_th(T) - E_th(300 K)] / V at the PALEOS density, which reproduces the measured rise of the alpha-Fe modulus to 0.6 percentage points down to 4.2 K. A smoothstep weight hands over to Nadal & Le Poac between 300 and 500 K, so G and dG/dT are continuous. Above T_m, where the superheated solid of the separate solid tables lies, G keeps its value at T_m.
    """
    from .iron_eos import T_melt_Fe

    T_m = T_melt_Fe(P)
    T = min(T, T_m)
    rho = density(T)
    C = (6.0 * np.pi**2) ** (2.0 / 3.0) * NP_F**2 / 3.0
    m = _M_FE / N_A
    G_300, rho_300 = _isotherm_300(key, P)
    t_300 = min(T_REF / T_m, _T_HAT_MAX)
    G0 = (G_300 * _np_J(t_300) - rho_300 * K_B * T_REF / (C * m)) / (1.0 - t_300)

    def nadal_le_poac(T):
        t = min(T / T_m, _T_HAT_MAX)
        return (G0 * (1.0 - t) + rho * K_B * T / (C * m)) / _np_J(t)

    if T >= _T_HANDOVER:
        return nadal_le_poac(T)
    softening = _slb_thermal_softening(key, _strain(key, rho)[0], rho, T)
    if not np.isfinite(softening):
        return nadal_le_poac(T)
    G_slb = nadal_le_poac(T_REF) - softening
    if T <= T_REF:
        return G_slb
    s = (T - T_REF) / (_T_HANDOVER - T_REF)
    w = s * s * (3.0 - 2.0 * s)
    return (1.0 - w) * G_slb + w * nadal_le_poac(T)


def liquid_iron_shear_modulus(rho, T):
    """Unrelaxed shear modulus [Pa] of liquid iron at density rho [kg/m3] and temperature T [K]."""
    c, b = LIQUID_FE
    return c * _cold('fee', _strain('fee', rho)[0]) + b * T


def liquid_mgsio3_shear_modulus(rho):
    """Unrelaxed shear modulus [Pa] of liquid MgSiO3 at density rho [kg/m3], held at its 3.0 g/cm3 value below the fitted range."""
    a, n = LIQUID_MGSIO3
    return a * (max(rho, 3000.0) / 3000.0) ** n
