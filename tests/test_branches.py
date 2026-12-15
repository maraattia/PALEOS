"""
States of the separate solid and liquid tables: the superheated solid up to 1.2 T_m and the supercooled liquid down to 0.5 T_m.

Above the melting curve the solid keeps the phase stable just below T_m(P), and below it the liquid continues its own EoS. Over these extents, on every sampled isobar up to the 1e5 K top of the tables, entropy rises on heating and C_P >= C_V > 0, and the shear modulus of the superheated solid does not rise on heating. Liquid iron where the Gruneisen parameter falls below 2/3 is omitted from the tables and skipped here.
"""

import numpy as np
import pytest

from paleos import iron_eos as fe
from paleos import mgsio3_eos as mg

SOLID_MAX, LIQUID_MIN, T_TOP = 1.2, 0.5, 1e5
PRESSURES = [1e5, 1e9, 2.5e9, 2.6e9, 6.5e9, 11e9, 13e9, 50e9, 98e9, 99e9, 150e9, 160e9, 200e9, 300e9, 500e9, 1e12, 1e13, 1e14]
N_T = 40


def _states(eos, P, T):
    """Entropy, C_P, and C_V along an isobar, NaN where the EoS has no state."""
    out = np.full((3, T.size), np.nan)
    for i, t in enumerate(T):
        try:
            out[:, i] = eos.specific_entropy(P, t), eos.isobaric_heat_capacity(P, t), eos.isochoric_heat_capacity(P, t)
        except (RuntimeError, ValueError):
            pass
    return out


def _check(eos, P, T, where):
    s, cp, cv = _states(eos, P, T)
    assert np.isfinite(s).all(), f"{where}: no state at {T[~np.isfinite(s)][:3]} K"
    assert (np.diff(s) > 0).all(), f"{where}: s does not rise on heating near {T[1:][np.diff(s) <= 0][:3]} K"
    assert (cv > 0).all() and (cp >= cv).all(), f"{where}: C_P >= C_V > 0 fails"


def _check_shear(eos, P, T, where):
    mu = np.array([eos.shear_modulus(P, t) for t in T])
    finite = np.isfinite(mu)
    assert (np.diff(mu[finite]) <= 0).all(), f"{where}: the shear modulus rises on heating above T_m"


def _solid_T(T_m):
    return np.linspace(T_m, min(SOLID_MAX * T_m, T_TOP), N_T)


def _liquid_T(T_m):
    return np.linspace(LIQUID_MIN * T_m, min(T_m, T_TOP), N_T)


@pytest.mark.parametrize("P", PRESSURES)
def test_mgsio3_superheated_solid(P, mgsio3_phases):
    T_m = mg.T_melt_MgSiO3(P)
    phase = mg.get_mgsio3_solid_phase(P, T_m)
    _check(mgsio3_phases[phase], P, _solid_T(T_m), f"MgSiO3 {phase} at {P:.3e} Pa")
    _check_shear(mgsio3_phases[phase], P, _solid_T(T_m), f"MgSiO3 {phase} at {P:.3e} Pa")


@pytest.mark.parametrize("P", PRESSURES)
def test_mgsio3_supercooled_liquid(P, mgsio3_phases):
    _check(mgsio3_phases['liquid'], P, _liquid_T(mg.T_melt_MgSiO3(P)), f"MgSiO3 liquid at {P:.3e} Pa")


@pytest.mark.parametrize("P", PRESSURES)
def test_iron_superheated_solid(P, iron_phases):
    T_m = fe.T_melt_Fe(P)
    if T_m >= T_TOP:
        pytest.skip("melting lies above the top of the tables")
    phase = fe.get_iron_solid_phase(P, T_m)
    _check(iron_phases[phase], P, _solid_T(T_m), f"iron {phase} at {P:.3e} Pa")
    _check_shear(iron_phases[phase], P, _solid_T(T_m), f"iron {phase} at {P:.3e} Pa")


@pytest.mark.parametrize("P", PRESSURES)
def test_iron_supercooled_liquid(P, iron_phases):
    liquid = iron_phases['liquid']
    T = np.array([t for t in _liquid_T(fe.T_melt_Fe(P)) if liquid.in_scope(P, t)])
    if T.size < 2:
        pytest.skip("liquid outside PALEOS scope")
    _check(liquid, P, T, f"iron liquid at {P:.3e} Pa")
