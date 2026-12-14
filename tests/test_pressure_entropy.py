"""
Pressure-entropy inversion (paleos/pressure_entropy.py) and its table check.

Isobars are seeded from the EoS on a coarse temperature grid, so the tests need none of the shipped tables. They check the physical rules a P-S table must obey: T(P, s) returns the entropy it was asked for and never falls with s, every first-order transition opens a band at its transition temperature whose width is the entropy jump of the EoS, the band's nabla_ad is the slope of the boundary, and the table check catches a broken temperature.
"""

import numpy as np
import pytest

from paleos.checks import ps_table_problems
from paleos.pressure_entropy import EntropyAxis, Material, _dlnT_tr_dlnP, _entropy, _segments, invert_isobar

M_MGSIO3 = 0.100387  # kg/mol


def seed(material, P, ppd=30):
    """Temperature nodes, entropies, and phase labels of one isobar from 100 K to 1e5 K, NaN where liquid iron is out of scope."""
    T = 10 ** np.linspace(2, 5, 3 * ppd + 1)
    labels = np.array([material.phase(P, t) for t in T], dtype=object)
    s = np.array([_entropy(material.eos(l), P, t) for l, t in zip(labels, T)])
    if material.name == 'iron':
        liq = material.eos('liquid')
        s = np.where([l == 'liquid' and not liq.in_scope(P, t) for l, t in zip(labels, T)], np.nan, s)
    return T, s, labels


def isobar(material, P, n_S=300):
    T, s, labels = seed(material, P)
    S = np.linspace(np.nanmin(s), np.nanmax(s), n_S)
    return invert_isobar(material, P, T, s, labels, S)


@pytest.fixture(scope="module")
def iron(iron_wrapper):
    return Material('iron', wrapper=iron_wrapper)


@pytest.fixture(scope="module")
def mgsio3(mgsio3_wrapper):
    return Material('mgsio3', wrapper=mgsio3_wrapper)


def test_axis_nodes_are_anchored_at_zero():
    a, b = EntropyAxis(1000.0, 0.01, -500.0, 3000.0), EntropyAxis(1000.0, 0.01, 100.0, 9000.0)
    shared = np.intersect1d(a.k, b.k)
    assert shared.size > 0
    np.testing.assert_array_equal(a.S[np.isin(a.k, shared)], b.S[np.isin(b.k, shared)])
    np.testing.assert_allclose(a.S, 1000.0 * np.sinh(0.01 * a.k), rtol=1e-15)
    assert a.S[0] <= -500.0 and a.S[-1] >= 3000.0


@pytest.mark.parametrize("name, P", [('iron', 1e5), ('iron', 1e10), ('iron', 1e12),
                                     ('mgsio3', 1e5), ('mgsio3', 1e10), ('mgsio3', 1e11), ('mgsio3', 1e13)])
def test_round_trip_and_monotone_temperature(name, P, iron, mgsio3):
    material = {'iron': iron, 'mgsio3': mgsio3}[name]
    rows = isobar(material, P)
    kinds = {r['kind'] for r in rows}
    assert kinds <= {'phase', 'band'}
    for r in rows:
        if r['kind'] == 'phase':
            assert abs(r['s_eos'] - r['s']) <= 1e-10 * (abs(r['s']) + r['cp'])
        else:
            assert 0 < r['x'] < 1
    T = np.array([r['T'] for r in sorted(rows, key=lambda r: r['k'])])
    assert np.all(np.diff(T) >= 0)


def test_band_width_is_the_fusion_entropy(mgsio3):
    """At 1 bar the orthoenstatite-liquid band opens on the melting curve and spans the calorimetric 41.99 J/(mol K) of Stebbins et al. (1984)."""
    from paleos.mgsio3_eos import T_melt_MgSiO3
    T, s, labels = seed(mgsio3, 1e5)
    bands = [p for p in _segments(mgsio3, 1e5, T, s, labels) if p['kind'] == 'band' and p['hi'] == 'liquid']
    assert len(bands) == 1
    band = bands[0]
    assert band['lo'] == 'solid-en'
    assert band['T_tr'] == pytest.approx(T_melt_MgSiO3(1e5), rel=1e-12)
    assert (band['S_hi'] - band['S_lo']) * M_MGSIO3 == pytest.approx(41.99, rel=1e-3)


def test_band_follows_the_lever_rule(mgsio3):
    T, s, labels = seed(mgsio3, 5e10)
    band = next(p for p in _segments(mgsio3, 5e10, T, s, labels) if p['kind'] == 'band')
    S_mid = 0.5 * (band['S_lo'] + band['S_hi'])
    row = invert_isobar(mgsio3, 5e10, T, s, labels, [S_mid])[0]
    a, b = band['state_lo'], band['state_hi']
    assert row['kind'] == 'band' and row['x'] == pytest.approx(0.5)
    assert row['T'] == band['T_tr']
    assert 1 / row['rho'] == pytest.approx(0.5 / a['rho'] + 0.5 / b['rho'], rel=1e-12)
    assert row['u'] == pytest.approx(0.5 * (a['u'] + b['u']), rel=1e-12)
    assert all(np.isnan(row[q]) for q in ('cp', 'cv', 'alpha', 'K_T', 'K_S', 'mu'))


@pytest.mark.parametrize("P", [5e9, 5e10, 5e11])
def test_band_nabla_ad_is_the_boundary_slope(mgsio3, P):
    """Above 2.55 GPa the MgSiO3 melting curve is the Fei et al. (2021) power law, T_m proportional to P^0.26."""
    from paleos.mgsio3_eos import T_melt_MgSiO3
    T_m = T_melt_MgSiO3(P)
    lo, hi = mgsio3.phase(P, T_m * 0.999), mgsio3.phase(P, T_m * 1.001)
    assert _dlnT_tr_dlnP(mgsio3, P, T_m, lo, hi) == pytest.approx(0.26, rel=1e-6)


def test_check_catches_a_broken_temperature(iron):
    P_rows = 10 ** (10 + np.arange(5) / 150)
    S = np.linspace(200.0, 2500.0, 60)
    rows = []
    for P in P_rows:
        T, s, labels = seed(iron, P)
        rows += invert_isobar(iron, P, T, s, labels, S)
    assert ps_table_problems(rows) == []
    victim = next(r for r in rows if r['kind'] == 'phase' and r['P'] == P_rows[2] and r['k'] == 30)
    victim['T'] *= 1.05
    problems = ps_table_problems(rows)
    assert any('[temperature_isobar]' in p or '[cp]' in p for p in problems)
    assert any('[nabla_ad]' in p for p in problems)


def test_field_narrower_than_the_sampling(iron):
    """At 5.05 GPa the delta-bcc field is under 1 K wide, inside one cell of the seed: both of its transitions are found."""
    P = 5.050488e9
    T, s, labels = seed(iron, P)
    pieces = _segments(iron, P, T, s, labels)
    delta = [p for p in pieces if p['kind'] == 'phase' and p['label'] == 'solid-delta-bcc']
    assert len(delta) == 1 and delta[0]['T'][-1] - delta[0]['T'][0] < 1.0
    assert all(np.all(np.diff(p['s']) > 0) for p in pieces if p['kind'] == 'phase')
    assert [p['lo'] + '+' + p['hi'] for p in pieces if p['kind'] == 'band'][-2:] == [
        'solid-gamma-fcc+solid-delta-bcc', 'solid-delta-bcc+liquid']
    assert {r['kind'] for r in isobar(iron, P)} <= {'phase', 'band'}


def test_band_slope_next_to_a_triple_point(iron):
    """0.2 MPa above the alpha-gamma-epsilon triple point the epsilon field is 0.01 K wide; the slopes of both bands
    still match the boundary fits of Dorogokupets et al. (2017)."""
    from paleos.iron_eos import T_alpha_epsilon, T_gamma_epsilon
    P, h = 7.300176e9, 1e-5
    T, s, labels = seed(iron, P)
    bands = {p['lo'] + '+' + p['hi']: p for p in _segments(iron, P, T, s, labels) if p['kind'] == 'band'}
    for name, f in (('solid-alpha-bcc+solid-epsilon-hcp', T_alpha_epsilon), ('solid-epsilon-hcp+solid-gamma-fcc', T_gamma_epsilon)):
        expected = np.log(f(P * (1 + h)) / f(P * (1 - h))) / np.log((1 + h) / (1 - h))
        assert bands[name]['nabla_ad'] == pytest.approx(expected, rel=1e-5)


def test_nodes_on_rounded_table_entropies(iron):
    """The 9-digit table entropy of a node can lie on the other side of S than the EoS entropy there, so the root sits
    just past the node the table points to. Nodes placed between the two values still converge."""
    from paleos.pressure_entropy import _entropy
    P = 151.938091e9
    T, s, labels = seed(iron, P)
    hcp = iron.eos('solid-epsilon-hcp')
    rounded = np.array([float(f"{v:.8e}") for v in s])
    pick = np.flatnonzero((np.array(labels) == 'solid-epsilon-hcp') & (rounded != s))[5:-5]
    S = 0.5 * (s[pick] + rounded[pick])
    rows = invert_isobar(iron, P, T, rounded, labels, S)
    assert len(rows) == S.size and {r['kind'] for r in rows} == {'phase'}
    for r in rows:
        assert abs(_entropy(hcp, P, r['T']) - r['s']) <= 1e-10 * abs(r['s'])
