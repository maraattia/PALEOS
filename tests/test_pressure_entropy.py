"""
Pressure-entropy inversion (paleos/pressure_entropy.py) and its table check.

Isobars are seeded from the EoS on a coarse temperature grid, so the tests need none of the shipped tables. They check the physical rules a P-S table must obey: T(P, s) returns the entropy it was asked for and never falls with s, a first-order transition opens a band at its transition temperature whose width is the entropy jump of the EoS and whose states follow the lever rule, the band's nabla_ad is the slope of the boundary, an entropy the isobar reaches twice is multivalued, and the table check catches a broken row.
"""

import numpy as np
import pytest

from paleos.checks import ps_table_problems
from paleos.pressure_entropy import Material, _dlnT_tr_dlnP, _entropy, _segments, _transition, invert_isobar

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


@pytest.fixture(scope="module")
def iron(iron_wrapper):
    return Material('iron', wrapper=iron_wrapper)


@pytest.fixture(scope="module")
def mgsio3(mgsio3_wrapper):
    return Material('mgsio3', wrapper=mgsio3_wrapper)


@pytest.mark.parametrize("name, P", [('iron', 1e5), ('iron', 5.050488e9), ('iron', 1e12),
                                     ('mgsio3', 1e5), ('mgsio3', 1e11), ('mgsio3', 1e13)])
def test_round_trip_and_monotone_temperature(name, P, iron, mgsio3):
    """At 5.05 GPa the delta-bcc field is under 1 K wide, inside one cell of the seed, and must still be found."""
    material = {'iron': iron, 'mgsio3': mgsio3}[name]
    T, s, labels = seed(material, P)
    rows = invert_isobar(material, P, T, s, labels, np.linspace(np.nanmin(s), np.nanmax(s), 60))
    assert {r['kind'] for r in rows} <= {'phase', 'band'}
    for r in rows:
        if r['kind'] == 'phase':
            assert material.phase(P, r['T']) == r['phase']
            assert abs(_entropy(material.eos(r['phase']), P, r['T']) - r['s']) <= 1e-10 * (abs(r['s']) + r['cp'])
        else:
            assert 0 < r['x'] < 1
    assert np.all(np.diff([r['T'] for r in rows]) >= 0)


def test_band_width_is_the_fusion_entropy(mgsio3):
    """At 1 bar the orthoenstatite-liquid band opens on the melting curve and spans the calorimetric 41.99 J/(mol K) of Stebbins et al. (1984)."""
    from paleos.mgsio3_eos import T_melt_MgSiO3
    T, s, labels = seed(mgsio3, 1e5)
    band = next(p for p in _segments(mgsio3, 1e5, T, s, labels) if p['kind'] == 'band' and p['hi'] == 'liquid')
    assert band['lo'] == 'solid-en'
    assert band['T_tr'] == pytest.approx(T_melt_MgSiO3(1e5), rel=1e-12)
    assert (band['S_hi'] - band['S_lo']) * M_MGSIO3 == pytest.approx(41.99, rel=1e-3)


def test_band_follows_the_lever_rule(mgsio3):
    """A quarter of the way into the brg-liquid band at 50 GPa, against the two phases evaluated directly at T_tr."""
    P = 5e10
    T, s, labels = seed(mgsio3, P)
    T_tr = next(p for p in _segments(mgsio3, P, T, s, labels) if p['kind'] == 'band')['T_tr']
    lo, hi = mgsio3.eos('solid-brg'), mgsio3.eos('liquid')
    s_lo, s_hi = lo.specific_entropy(P, T_tr), hi.specific_entropy(P, T_tr)
    row = invert_isobar(mgsio3, P, T, s, labels, [s_lo + 0.25 * (s_hi - s_lo)])[0]
    assert row['kind'] == 'band' and row['phase'] == 'solid-brg+liquid'
    assert row['x'] == pytest.approx(0.25, rel=1e-9)
    assert row['T'] == pytest.approx(T_tr, rel=1e-15)
    assert 1 / row['rho'] == pytest.approx(0.75 / lo.density(P, T_tr) + 0.25 / hi.density(P, T_tr), rel=1e-12)
    u = 0.75 * lo.specific_internal_energy(P, T_tr) + 0.25 * hi.specific_internal_energy(P, T_tr)
    assert row['u'] == pytest.approx(u, rel=1e-12)
    assert all(np.isnan(row[q]) for q in ('cp', 'cv', 'alpha', 'K_T', 'K_S', 'mu'))


def _slope(f, x, h=1e-6):
    return np.log(f(x * (1 + h)) / f(x * (1 - h))) / np.log((1 + h) / (1 - h))


@pytest.mark.parametrize("case", ['melting', 'triple point', 'steep'])
def test_band_nabla_ad_is_the_boundary_slope(case, iron, mgsio3):
    """MgSiO3 melting on the Fei et al. (2021) branch at 50 GPa, the iron alpha-epsilon and epsilon-gamma bands 0.2 MPa
    above their triple point (fields 0.01 K wide), and brg-ppv at 113.5 GPa and 143 K (slope about 113)."""
    from paleos.iron_eos import T_alpha_epsilon, T_gamma_epsilon
    from paleos.mgsio3_eos import P_brg_ppv, T_melt_MgSiO3
    if case == 'melting':
        P = 5e10
        T_m = T_melt_MgSiO3(P)
        assert _dlnT_tr_dlnP(mgsio3, P, T_m, 'solid-brg', 'liquid') == pytest.approx(_slope(T_melt_MgSiO3, P), rel=1e-6)
    elif case == 'triple point':
        P = 7.300176e9
        T, s, labels = seed(iron, P)
        bands = {p['lo'] + '+' + p['hi']: p['nabla_ad'] for p in _segments(iron, P, T, s, labels) if p['kind'] == 'band'}
        assert bands['solid-alpha-bcc+solid-epsilon-hcp'] == pytest.approx(_slope(T_alpha_epsilon, P), rel=1e-5)
        assert bands['solid-epsilon-hcp+solid-gamma-fcc'] == pytest.approx(_slope(T_gamma_epsilon, P), rel=1e-5)
    else:
        P = 1.135011e11
        T_tr = _transition(mgsio3, P, 100.0, 200.0, 'solid-ppv')
        expected = 1.0 / _slope(P_brg_ppv, T_tr)
        assert expected > 100
        assert _dlnT_tr_dlnP(mgsio3, P, T_tr, 'solid-ppv', 'solid-brg') == pytest.approx(expected, rel=1e-5)


def test_multivalued_node_at_the_pyroxene_triple_point(mgsio3):
    """At 6.505 GPa LP-CEn returns above HP-CEn on heating with a drop in s, so the two runs overlap in entropy."""
    P = 6.505e9
    T, s, labels = seed(mgsio3, P, ppd=150)
    runs = [p for p in _segments(mgsio3, P, T, s, labels) if p['kind'] == 'phase']
    i = next(i for i in range(len(runs) - 1) if runs[i]['label'] == 'solid-hpcen' and runs[i + 1]['label'] == 'solid-lpcen')
    overlap = (runs[i + 1]['s'][0], runs[i]['s'][-1])
    assert overlap[0] < overlap[1]
    rows = invert_isobar(mgsio3, P, T, s, labels, np.linspace(*overlap, 5)[1:-1])
    assert [r['kind'] for r in rows] == ['multivalued'] * 3
    assert all(np.isnan(r['T']) for r in rows)


def test_water_isobar(water):
    """Water has no bands, each label is the AQUA phase at its temperature, and nabla_ad follows the table's own isentropes."""
    material = Material('water', wrapper=water)
    P = 1e9
    T, s, labels = seed(material, P)
    rows = invert_isobar(material, P, T, s, labels, np.linspace(np.nanmin(s), np.nanmax(s), 60))
    assert {r['kind'] for r in rows} == {'phase'}
    assert np.all(np.diff([r['T'] for r in rows]) >= 0)
    for r in rows[::6]:
        assert r['phase'] == water.phase(P, r['T'])
        assert abs(water.specific_entropy(P, r['T']) - r['s']) <= 1e-8 * (abs(r['s']) + 1e3)
    S = np.array([r['s'] for r in rows[15:45:6]])
    T_lo, T_hi = ([r['T'] for r in invert_isobar(material, P * f, *seed(material, P * f), S)] for f in (0.999, 1.001))
    for r, a, b in zip(rows[15:45:6], T_lo, T_hi):
        assert r['nabla_ad'] == pytest.approx(np.log(b / a) / np.log(1.001 / 0.999), rel=1e-2)


@pytest.fixture(scope="module")
def iron_block(iron):
    """Rows of five consecutive 150 ppd iron isobars near 10 GPa, crossing the alpha-epsilon, epsilon-gamma, and melting bands."""
    rows = []
    for P in 10 ** (10 + np.arange(5) / 150):
        T, s, labels = seed(iron, P)
        rows += invert_isobar(iron, P, T, s, labels, np.linspace(200.0, 2500.0, 60))
    return rows


def test_the_check_catches_a_broken_temperature(iron_block):
    assert ps_table_problems(iron_block) == []
    rows = [dict(r) for r in iron_block]
    victim = next(r for r in rows if r['kind'] == 'phase' and r['P'] == 10 ** (10 + 2 / 150) and r['k'] == 30)
    victim['T'] *= 1.05
    problems = ps_table_problems(rows)
    assert any(p.startswith('[nabla_ad]') for p in problems)
    assert any(p.startswith('[temperature_isobar]') or p.startswith('[cp]') for p in problems)


def test_the_check_catches_a_band_off_the_lever_rule(iron_block):
    rows = [dict(r) for r in iron_block]
    victim = next(r for r in rows if r['phase'] == 'solid-gamma-fcc+liquid' and 0.3 < r['x'] < 0.7)
    victim['rho'] *= 1.01
    assert any(p.startswith('[band]') for p in ps_table_problems(rows))
