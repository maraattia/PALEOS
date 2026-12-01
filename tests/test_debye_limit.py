"""
Low-temperature limit of the Debye thermal models.

Wolf15 (bridgmanite), Sakai16 (postperovskite), and Miozzi20 (hcp iron) evaluate the Debye heat capacity and entropy by quadrature up to Theta/T = 100 and by the T^3 law beyond. At high compression and low temperature Theta/T exceeds 100, and the heat capacity, the entropy, and through them alpha and nabla_ad must stay positive and continuous across that switch.
"""

import numpy as np
import pytest

from paleos import iron_eos as fe
from paleos import mgsio3_eos as mg


def wolf15():
    eos = mg.Wolf15(x_Fe=0.0)
    p = eos.params_0Fe
    return eos, lambda V: eos._debye_temperature(V, p), lambda V, T: eos._isochoric_heat_capacity_single(V, T, p), lambda V, T: eos._entropy_single(V, T, p), p["V0"]


def sakai16():
    eos = mg.Sakai16()
    return eos, eos._debye_temperature, eos._isochoric_heat_capacity_molar, eos._entropy_molar, eos.params["V0"]


def miozzi20():
    eos = fe.Miozzi20()
    return eos, eos._debye_temperature, eos._isochoric_heat_capacity, eos._entropy, eos.params["V0"]


@pytest.mark.parametrize("build", [wolf15, sakai16, miozzi20], ids=["Wolf15", "Sakai16", "Miozzi20"])
def test_debye_terms_are_continuous_at_the_t3_switch(build):
    """C_V and the thermal entropy just above and below Theta/T = 100 agree, and both follow T^3 beyond it."""
    _, theta, cv, s, V0 = build()
    V = 0.6 * V0
    Th = theta(V)
    s_th = lambda V, T: s(V, T) - s(V, Th / 1e4)  # the T^3 term is 1e-12 of its x = 100 value there
    lo, hi = Th / 100.01, Th / 99.99
    assert cv(V, lo) == pytest.approx(cv(V, hi), rel=1e-3)
    assert s_th(V, lo) == pytest.approx(s_th(V, hi), rel=1e-3)
    assert cv(V, lo) > 0.0 and s_th(V, lo) > 0.0
    assert cv(V, Th / 200.0) == pytest.approx(cv(V, Th / 100.01) / 2.0**3 * (100.01 / 100.0) ** 3, rel=1e-3)


def test_postperovskite_stays_finite_where_theta_over_t_exceeds_100():
    """At 100 TPa and 70 K Theta/T is above 100: C_P, alpha, and nabla_ad must be positive and finite."""
    ppv = mg.Sakai16()
    P, T = 1e14, 70.0
    assert ppv.isobaric_heat_capacity(P, T) > 0.0
    assert ppv.thermal_expansion(P, T) > 0.0
    assert np.isfinite(ppv.adiabatic_gradient(P, T)) and ppv.adiabatic_gradient(P, T) > 0.0
