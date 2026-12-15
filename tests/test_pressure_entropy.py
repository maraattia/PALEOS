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
            assert material.phase(P, r['T']) == r['phase']
            assert abs(_entropy(material.eos(r['phase']), P, r['T']) - r['s']) <= 1e-10 * (abs(r['s']) + r['cp'])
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
    """A quarter of the way into the brg-liquid band at 50 GPa, against the two phases evaluated directly at T_tr."""
    P = 5e10
    T, s, labels = seed(mgsio3, P)
    band = next(p for p in _segments(mgsio3, P, T, s, labels) if p['kind'] == 'band')
    T_tr = band['T_tr']
    lo, hi = mgsio3.eos('solid-brg'), mgsio3.eos('liquid')
    s_lo, s_hi = lo.specific_entropy(P, T_tr), hi.specific_entropy(P, T_tr)
    assert s_hi > s_lo and band['lo'] == 'solid-brg' and band['hi'] == 'liquid'
    row = invert_isobar(mgsio3, P, T, s, labels, [s_lo + 0.25 * (s_hi - s_lo)])[0]
    assert row['kind'] == 'band' and row['phase'] == 'solid-brg+liquid'
    assert row['x'] == pytest.approx(0.25, rel=1e-9)
    assert row['T'] == pytest.approx(T_tr, rel=1e-15)
    v = 0.75 / lo.density(P, T_tr) + 0.25 / hi.density(P, T_tr)
    assert 1 / row['rho'] == pytest.approx(v, rel=1e-12)
    u = 0.75 * lo.specific_internal_energy(P, T_tr) + 0.25 * hi.specific_internal_energy(P, T_tr)
    assert row['u'] == pytest.approx(u, rel=1e-12)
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


def test_band_slope_of_a_boundary_steep_in_T(mgsio3):
    """At 113.5 GPa and 143 K the brg-ppv line has d ln T / d ln P of about 113, too steep for a bracket in T."""
    from paleos.mgsio3_eos import P_brg_ppv
    from paleos.pressure_entropy import _transition
    P = 1.135011e11
    T_tr = _transition(mgsio3, P, 100.0, 200.0, 'solid-ppv')
    h = 1e-6
    expected = 1.0 / (np.log(P_brg_ppv(T_tr * (1 + h)) / P_brg_ppv(T_tr * (1 - h))) / np.log((1 + h) / (1 - h)))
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
    """Water has no per-phase classes: no bands, the label of each node is the AQUA phase at its temperature."""
    material = Material('water', wrapper=water)
    P = 1e9
    T, s, labels = seed(material, P)
    S = np.linspace(np.nanmin(s), np.nanmax(s), 200)
    rows = invert_isobar(material, P, T, s, labels, S)
    assert {r['kind'] for r in rows} == {'phase'}
    assert np.all(np.diff([r['T'] for r in rows]) >= 0)
    # nabla_ad follows the table's own isentropes: T(P, s) on two nearby isobars at the same s
    S_mid = np.array([r['s'] for r in rows[50:150:20]])
    T_lo, T_hi = ([r['T'] for r in invert_isobar(material, P * f, *seed(material, P * f), S_mid)] for f in (0.999, 1.001))
    for r, a, b in zip(rows[50:150:20], T_lo, T_hi):
        assert r['nabla_ad'] == pytest.approx(np.log(b / a) / np.log(1.001 / 0.999), rel=1e-2)
    for r in rows[::10]:
        assert r['phase'] == water.phase(P, r['T'])
        assert abs(water.specific_entropy(P, r['T']) - r['s']) <= 1e-8 * (abs(r['s']) + 1e3)
        assert all(np.isfinite(r[q]) for q in ('mmw', 'x_ion', 'x_d'))


@pytest.fixture(scope="module")
def iron_block(iron):
    """Rows of five consecutive 150 ppd iron isobars near 10 GPa, with alpha-epsilon and epsilon-gamma bands."""
    rows = []
    for P in 10 ** (10 + np.arange(5) / 150):
        T, s, labels = seed(iron, P)
        rows += invert_isobar(iron, P, T, s, labels, np.linspace(200.0, 2500.0, 60))
    return rows


def _corrupt(rows, pick, change):
    rows = [dict(r) for r in rows]
    victim = next(r for r in rows if pick(r))
    change(victim)
    return rows, victim


@pytest.mark.parametrize("tag, pick, change", [
    ('round_trip', lambda r: r['kind'] == 'phase', lambda r: r.update(s_eos=r['s'] + 1e-6 * (abs(r['s']) + r['cp']))),
    ('converged', lambda r: r['kind'] == 'phase', lambda r: r.update(kind='failed')),
    ('multivalued', lambda r: r['kind'] == 'phase', lambda r: r.update(kind='multivalued', phase='multivalued')),
    ('K_S', lambda r: r['kind'] == 'phase' and r['k'] == 30 and abs(np.log10(r['P']) - 10 - 2 / 150) < 1e-9,
     lambda r: r.update(K_S=1.3 * r['K_S'], K_T=1.3 * r['K_T'])),
    ('band', lambda r: r['kind'] == 'band', lambda r: r.update(rho=np.nan)),
    ('band', lambda r: r['phase'] == 'solid-gamma-fcc+liquid' and 0.3 < r['x'] < 0.7, lambda r: r.update(rho=1.01 * r['rho'])),
])
def test_each_rule_catches_its_defect(iron_block, tag, pick, change):
    assert ps_table_problems(iron_block) == []
    rows, victim = _corrupt(iron_block, pick, change)
    assert any(p.startswith(f'[{tag}]') for p in ps_table_problems(rows))


def test_allowed_multivalued_nodes_pass(iron_block):
    rows, victim = _corrupt(iron_block, lambda r: r['kind'] == 'phase', lambda r: r.update(kind='multivalued', phase='multivalued'))
    allow = lambda c: np.asarray(c['P']) == victim['P']
    assert not any(p.startswith('[multivalued]') for p in ps_table_problems(rows, allow_multivalued=allow))


class _TwoPhase:
    """Two phases with s = 1000 ln T (+ 300 for B), B stable in [T_b0, T_b1): a minimal material for the failure paths."""

    name, bands, labels, extras, nabla_from_entropy = 'toy', True, {'A': 'A', 'B': 'B'}, (), False

    def __init__(self, T_b0, T_b1, gap=None):
        self.T_b0, self.T_b1, self.gap = T_b0, T_b1, gap

    def phase(self, P, T):
        return 'B' if self.T_b0 <= T < self.T_b1 else 'A'

    def eos(self, label):
        outer = self

        class _Eos:
            def specific_entropy(self, P, T):
                if label == 'B' and outer.gap and outer.gap[0] <= T <= outer.gap[1]:
                    raise RuntimeError('no state')
                return 1000.0 * np.log(T) + (300.0 if label == 'B' else 0.0)

            def isobaric_heat_capacity(self, P, T):
                return 1000.0

            def density(self, P, T):
                return 5000.0

            def specific_internal_energy(self, P, T):
                return 1000.0 * T

        return _Eos()


def test_a_run_without_entropy_at_its_end_fails_its_nodes():
    toy = _TwoPhase(1050.0, 1e9, gap=(1050.0, 1050.0 * (1 + 1e-6)))
    T = 10 ** np.linspace(2, 4, 61)
    labels = [toy.phase(1e9, t) for t in T]
    s = np.array([toy.eos(l).specific_entropy(1e9, t) for l, t in zip(labels, T)])
    S = np.linspace(s[0], s[-1], 200)
    rows = invert_isobar(toy, 1e9, T, s, labels, S)
    assert len(rows) == S.size
    assert [r['kind'] == 'failed' for r in rows] == list(S > 1000 * np.log(1050.0))


def test_a_field_inside_one_sample_interval_is_not_mislabelled():
    """B is stable for 0.5 K between two nodes of A: a node whose temperature lands there fails, it is not written as A."""
    toy = _TwoPhase(1050.0, 1050.5)
    T = 10 ** np.linspace(2, 4, 301)
    labels = [toy.phase(1e9, t) for t in T]
    s = np.array([toy.eos(l).specific_entropy(1e9, t) for l, t in zip(labels, T)])
    rows = invert_isobar(toy, 1e9, T, s, labels, [1000.0 * np.log(1050.3)])
    assert rows[0]['kind'] == 'failed'
