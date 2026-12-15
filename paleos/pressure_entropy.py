"""
Pressure-entropy tables: temperature and every tabulated property as functions of pressure and specific entropy.

Each isobar of a PALEOS P-T table is inverted for T(P, S). Along an isobar the entropy of the stable phase rises with T inside a phase where C_P > 0 and jumps upward at a first-order transition where Delta S > 0. Where both hold, T(P, S) is single valued and non-decreasing. A transition at T_tr(P) opens a coexistence band between the entropies S_lo and S_hi of the two phases at T_tr. Inside the band T = T_tr, the specific volume and internal energy follow the lever rule in the mass fraction x = (S - S_lo) / (S_hi - S_lo) of the high-entropy phase, and the isentrope follows the boundary, nabla_ad = d ln T_tr / d ln P. C_P, C_V, alpha, K_T, K_S, and mu have no single-phase value there and are NaN.

The P-T table seeds each inversion and the equation of state refines it: transition temperatures come from bisecting the material's own phase function, and T(P, S) from safeguarded Newton steps on the entropy of the phase class, (d ln T / dS)_P = 1 / C_P. Water is one tabulated EoS, AQUA, which spreads each first-order transition over one of its own cells: its entropy is continuous across phase changes, and they open no band. Where either condition above fails (s falling on heating within a phase, as in AQUA between 16 and 27 GPa, or Delta S < 0 across a transition, as at the MgSiO3 pyroxene triple point), the isobar reaches an entropy more than once, and the node is written as NaN with the phase label 'multivalued'.

Entropy nodes are uniform in u = asinh(S / S0), linear for |S| << S0 and logarithmic for |S| >> S0. The zero of S is set by the reference states. S0 and the node step are chosen per material from the resolution of the P-T table.
"""

import numpy as np

QUANTITIES = ('rho', 'u', 'cp', 'cv', 'alpha', 'nabla_ad', 'K_T', 'K_S', 'mu')
WATER_EXTRAS = ('mmw', 'x_ion', 'x_d')
_METHODS = {
    'rho': 'density', 'u': 'specific_internal_energy', 'cp': 'isobaric_heat_capacity',
    'cv': 'isochoric_heat_capacity', 'alpha': 'thermal_expansion', 'nabla_ad': 'adiabatic_gradient',
    'K_T': 'isothermal_bulk_modulus', 'K_S': 'adiabatic_bulk_modulus', 'mu': 'shear_modulus',
    'mmw': 'mmw', 'x_ion': 'ionization_fraction', 'x_d': 'dissociation_fraction',
}
_N_SUB = 8          # interior samples per P-T cell when searching for phase changes
_REL_TOL_T = 1e-13  # relative tolerance of transition temperatures
_DLNP = 1e-6        # relative pressure step of d ln T_tr / d ln P


class EntropyAxis:
    """Entropy nodes S_k = S0 sinh(k du) for integer k, covering [S_min, S_max] [J/(kg K)].

    Anchoring the nodes at u = 0 makes two axes with the same S0 and du share their nodes, as the log axes of the P-T tables do.
    """

    def __init__(self, S0, du, S_min, S_max):
        self.S0, self.du = float(S0), float(du)
        k_min = int(np.floor(np.arcsinh(S_min / S0) / du))
        k_max = int(np.ceil(np.arcsinh(S_max / S0) / du))
        self.k = np.arange(k_min, k_max + 1)
        self.u = self.k * self.du
        self.S = self.S0 * np.sinh(self.u)

    def __len__(self):
        return self.S.size

    def to_u(self, S):
        return np.arcsinh(np.asarray(S) / self.S0)


class Material:
    """Phase function, per-phase EoS classes, and table phase labels of one material.

    Parameters
    ----------
    name : str
        'iron', 'mgsio3', or 'water'.
    water_table : str, optional
        Path to the AQUA P-T table, required for water.
    wrapper : IronEoS, MgSiO3EoS, or WaterEoS, optional
        An existing wrapper to reuse, which saves building the RTpress liquid or loading the AQUA table again.
    """

    _IRON_LABELS = {
        'solid-alpha': 'solid-alpha-bcc', 'solid-delta': 'solid-delta-bcc',
        'solid-gamma': 'solid-gamma-fcc', 'solid-epsilon': 'solid-epsilon-hcp', 'liquid': 'liquid',
    }

    def __init__(self, name, water_table=None, wrapper=None):
        self.name = name
        if name == 'iron':
            from paleos.iron_eos import IronEoS
            wrapper = wrapper or IronEoS()
            self._map = wrapper._phase_eos_map
            self._phase = wrapper.phase
            self.labels = dict(self._IRON_LABELS)
            self.bands = True
        elif name == 'mgsio3':
            from paleos.mgsio3_eos import MgSiO3EoS
            wrapper = wrapper or MgSiO3EoS()
            self._map = wrapper._phase_eos_map
            self._phase = wrapper.phase
            self.labels = {k: k for k in self._map}
            self.bands = True
        elif name == 'water':
            from paleos.water_eos import WaterEoS
            if wrapper is None and water_table is None:
                raise ValueError("water needs the path to the AQUA P-T table")
            wrapper = wrapper or WaterEoS(water_table)
            self._eos = wrapper._eos
            self._phase = wrapper.phase
            self.labels = None
            self.bands = False
        else:
            raise ValueError(f"unknown material {name!r}")
        self.extras = WATER_EXTRAS if name == 'water' else ()
        # The AQUA nabla_ad column disagrees with the corrected entropy, and T(P, S) follows the entropy
        self.nabla_from_entropy = name == 'water'

    def phase(self, P, T):
        """Table phase label of the stable phase."""
        label = self._phase(P, T)
        return label if self.labels is None else self.labels[label]

    def eos(self, label):
        """EoS instance behind a table phase label."""
        if not self.bands:
            return self._eos
        api = next(k for k, v in self.labels.items() if v == label)
        return self._map[api]


def _entropy(eos, P, T):
    """Specific entropy, NaN where the EoS has no state (a liquid volume solve that fails, for instance)."""
    try:
        return float(eos.specific_entropy(P, T))
    except Exception:
        return np.nan


def _transition(material, P, T_a, T_b, label_a):
    """Temperature in (T_a, T_b) where the phase changes from label_a, by bisection on the phase function."""
    lo, hi = T_a, T_b
    while hi - lo > _REL_TOL_T * hi:
        mid = 0.5 * (lo + hi)
        if material.phase(P, mid) == label_a:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _phase_changes(material, P, T_a, T_b, label_a, label_b):
    """Every phase change between two adjacent P-T nodes, as a list of (T_tr, label_left, label_right)."""
    T_sub = np.exp(np.linspace(np.log(T_a), np.log(T_b), _N_SUB + 2))
    labels = [label_a] + [material.phase(P, T) for T in T_sub[1:-1]] + [label_b]
    out = []
    for i in range(len(T_sub) - 1):
        # A field narrower than the sampling can sit inside one sub-interval: continue until the label of its end
        label, lo = labels[i], T_sub[i]
        for _ in range(len(material.labels or ()) + 1):
            if label == labels[i + 1]:
                break
            T_tr = _transition(material, P, lo, T_sub[i + 1], label)
            right = material.phase(P, T_tr * (1 + 4 * _REL_TOL_T))
            out.append((T_tr, label, right))
            label, lo = right, T_tr * (1 + 4 * _REL_TOL_T)
        else:
            raise RuntimeError(f"phase changes between {T_sub[i]:.6f} and {T_sub[i + 1]:.6f} K at P = {P:.6e} Pa do not end in {labels[i + 1]}")
    return out


def _dlnT_tr_dlnP(material, P, T_tr, label_lo, label_hi, width=1e-4):
    """Slope d ln T_tr / d ln P of a phase boundary, from transition temperatures bisected at nearby pressures.

    The temperature bracket is at most +-width relative, half the narrower of the two neighboring fields. A field a fraction of a kelvin wide next to a triple point then still holds the bracket, and the pressure step shrinks with it. Central where the same two phases meet on both sides, one-sided next to a triple point. A boundary too steep in T for the bracket goes to _dlnT_tr_dlnP_steep.
    """
    eps = min(1e-4, width)
    dlnP = min(_DLNP, eps / 20)
    T_at = {0: T_tr}
    for sign in (-1, 1):
        P_i = P * (1 + sign * dlnP)
        T_a, T_b = T_tr * (1 - eps), T_tr * (1 + eps)
        if material.phase(P_i, T_a) == label_lo and material.phase(P_i, T_b) == label_hi:
            T_at[sign] = _transition(material, P_i, T_a, T_b, label_lo)
    lo, hi = min(T_at), max(T_at)
    if lo == hi:
        return _dlnT_tr_dlnP_steep(material, P, T_tr, label_lo, label_hi, eps)
    return np.log(T_at[hi] / T_at[lo]) / np.log((1 + hi * dlnP) / (1 + lo * dlnP))


def _dlnT_tr_dlnP_steep(material, P, T_tr, label_lo, label_hi, eps):
    """Slope of a boundary too steep in T for a temperature bracket: the inverse of d ln P_tr / d ln T, from transition pressures bisected at T_tr (1 +- eps). NaN if the two phases do not meet within 0.1% of P on both sides."""
    lnP = []
    for sign in (-1, 1):
        T_i = T_tr * (1 + sign * eps)
        for w in (1e-6, 1e-5, 1e-4, 1e-3):
            P_a, P_b = P * (1 - w), P * (1 + w)
            l_a = material.phase(P_a, T_i)
            if {l_a, material.phase(P_b, T_i)} == {label_lo, label_hi}:
                break
        else:
            return np.nan
        while P_b - P_a > _REL_TOL_T * P_b:
            mid = 0.5 * (P_a + P_b)
            if material.phase(mid, T_i) == l_a:
                P_a = mid
            else:
                P_b = mid
        lnP.append(np.log(0.5 * (P_a + P_b)))
    dlnP_dlnT = (lnP[1] - lnP[0]) / np.log((1 + eps) / (1 - eps))
    return 1.0 / dlnP_dlnT if dlnP_dlnT != 0 else np.nan


def _invert(eos, P, S, T_a, T_b, s_a, s_b, T_lo=None, T_hi=None):
    """T with s(P, T) = S, or NaN if no root converges. Returns (T, s(T)).

    The first guess interpolates between (T_a, s_a) and (T_b, s_b), the table nodes around S. The solve brackets [T_lo, T_hi], by default the same nodes. The caller widens it by a node on each side, because the 9-digit table entropy can put a node value on the wrong side of S.

    Newton steps in ln T use (d ln T / dS)_P = 1 / C_P. A step that leaves the bracket, or that does not halve the previous one, is replaced by bisection (rtsafe of Press et al. 2007, Sect. 9.4). A C_P that disagrees with T ds/dT, as in parts of the AQUA water table, then slows the solve without misleading it. The solve stops at 1e-12 of the largest of |s_a|, |s_b|, and |S|, or, once the bracket collapses, at 1e-8 of it.
    """
    x = np.log(T_a) + np.log(T_b / T_a) * np.clip((S - s_a) / (s_b - s_a), 0.0, 1.0) if s_b != s_a else 0.5 * np.log(T_a * T_b)
    lo, hi = np.log(T_lo or T_a), np.log(T_hi or T_b)
    dx_old = hi - lo
    # Relative to the largest entropy at hand, which is finite where S itself crosses zero
    scale = max(abs(s_a), abs(s_b), abs(S), 1e-300)
    for _ in range(300):
        T = np.exp(x)
        s = _entropy(eos, P, T)
        if not np.isfinite(s):
            return np.nan, np.nan
        r = s - S
        if abs(r) <= 1e-12 * scale:
            return T, s
        if r < 0:
            lo = x
        else:
            hi = x
        if hi - lo < 1e-14:  # 1e-14 relative in T, above the float spacing of ln T
            return (T, s) if abs(r) <= 1e-8 * scale else (np.nan, np.nan)
        try:
            cp = eos.isobaric_heat_capacity(P, T)
        except Exception:
            cp = np.nan
        step = -r / cp if np.isfinite(cp) and cp > 0 else np.inf
        if not lo < x + step < hi or abs(2 * step) > abs(dx_old):
            step = 0.5 * (lo + hi) - x
        dx_old = step
        x = x + step
    return np.nan, np.nan


def _isentropic_gradient(eos, P, T, h=1e-5):
    """(d ln T / d ln P)_S = -(ds/d ln P)_T / (ds/d ln T)_P, by central differences of the EoS entropy, NaN where s does not rise with T."""
    s_T = (_entropy(eos, P, T * (1 + h)) - _entropy(eos, P, T * (1 - h))) / np.log((1 + h) / (1 - h))
    s_P = (_entropy(eos, P * (1 + h), T) - _entropy(eos, P * (1 - h), T)) / np.log((1 + h) / (1 - h))
    return -s_P / s_T if s_T > 0 else np.nan


def _state(material, eos, P, T, extras):
    """Every tabulated quantity of one phase at (P, T)."""
    out = {}
    for q in QUANTITIES + extras:
        try:
            out[q] = float(getattr(eos, _METHODS[q])(P, T))
        except Exception:
            out[q] = np.nan
    return out


def _segments(material, P, T_nodes, s_nodes, labels):
    """Pieces of one isobar in order of rising entropy: runs of one phase ('phase') and the coexistence bands between them ('band').

    A run ends at a phase change, at a missing node, or at the edge of the table. Missing nodes leave holes in entropy that no P-S node fills.
    """
    runs, cur = [], None
    for j in range(T_nodes.size):
        if not np.isfinite(s_nodes[j]):
            cur = None
            continue
        if cur is None:
            cur = {'label': labels[j], 'j': [], 'T_lo': T_nodes[j], 'T_hi': None, 'tr_lo': False, 'tr_hi': False}
            runs.append(cur)
        elif material.bands:
            for T_tr, _, right in _phase_changes(material, P, T_nodes[j - 1], T_nodes[j], cur['label'], labels[j]):
                cur['T_hi'], cur['tr_hi'] = T_tr, True
                cur = {'label': right, 'j': [], 'T_lo': T_tr, 'T_hi': None, 'tr_lo': True, 'tr_hi': False}
                runs.append(cur)
            if cur['label'] != labels[j]:
                raise RuntimeError(f"the run of {cur['label']} reaches a {labels[j]} node at P = {P:.6e} Pa, T = {T_nodes[j]:.6f} K")
        cur['j'].append(j)
    pieces = []
    for run in runs:
        if run['T_hi'] is None:
            run['T_hi'] = T_nodes[run['j'][-1]]
        eos = material.eos(run['label'])
        inner = [j for j in run['j'] if run['T_lo'] < T_nodes[j] < run['T_hi']]
        T_curve = np.array([run['T_lo']] + [T_nodes[j] for j in inner] + [run['T_hi']])
        s_curve = np.array([_entropy(eos, P, run['T_lo'])] + [s_nodes[j] for j in inner] + [_entropy(eos, P, run['T_hi'])])
        if pieces and run['tr_lo'] and s_curve[0] > pieces[-1]['s'][-1]:
            # A transition with Delta S <= 0 opens no band: the two runs overlap in entropy, and invert_isobar marks the overlap
            lo = pieces[-1]
            band = {'kind': 'band', 'T_tr': run['T_lo'], 'lo': lo['label'], 'hi': run['label'], 'S_lo': lo['s'][-1], 'S_hi': s_curve[0]}
            band['state_lo'] = _state(material, lo['eos'], P, band['T_tr'], ())
            band['state_hi'] = _state(material, eos, P, band['T_tr'], ())
            width = 0.5 * min(band['T_tr'] - lo['T'][0], run['T_hi'] - band['T_tr']) / band['T_tr']
            band['nabla_ad'] = _dlnT_tr_dlnP(material, P, band['T_tr'], band['lo'], band['hi'], width)
            pieces.append(band)
        # An endpoint where the EoS has no entropy makes the run unusable, and its nodes become failed rows
        pieces.append({'kind': 'phase', 'label': run['label'], 'eos': eos, 'T': T_curve, 's': s_curve,
                       'broken': not np.isfinite(s_curve).all()})
    return pieces


def invert_isobar(material, P, T_nodes, s_nodes, labels, S_nodes):
    """Rows of the P-S table on one isobar.

    Parameters
    ----------
    material : Material
    P : float
        Pressure [Pa].
    T_nodes, s_nodes, labels : array_like
        Temperature [K], entropy [J/(kg K)], and phase label of the P-T table along this isobar, NaN entropy where the table has no row.
    S_nodes : array_like
        Entropy nodes of the P-S table [J/(kg K)].

    Returns
    -------
    list of dict
        One row per entropy node inside the isobar's entropy range and outside its holes, with the P-S columns plus 'k' (index into S_nodes), 's_eos' (entropy of the EoS at the tabulated state, for the round-trip check), and 'kind' ('phase', 'band', 'multivalued', or 'failed' where no root converged).
    """
    T_nodes = np.asarray(T_nodes, dtype=float)
    s_nodes = np.asarray(s_nodes, dtype=float)
    pieces = _segments(material, P, T_nodes, s_nodes, labels)
    extras = material.extras
    nan_row = {q: np.nan for q in QUANTITIES + extras}
    # A broken run covers the whole gap to its neighboring runs: none of its nodes can go missing without a row
    for j, piece in enumerate(pieces):
        if piece['kind'] == 'phase' and piece['broken']:
            prev = next((q for q in reversed(pieces[:j]) if q['kind'] == 'phase'), None)
            nxt = next((q for q in pieces[j + 1:] if q['kind'] == 'phase'), None)
            lo = np.nanmax(prev['s']) if prev is not None else np.nanmin(piece['s'])
            hi = np.nanmin(nxt['s']) if nxt is not None else np.nanmax(piece['s'])
            piece['range'] = (lo, hi)
    rows = []
    for k, S in enumerate(S_nodes):
        hits = []
        for piece in pieces:
            if piece['kind'] == 'band':
                if piece['S_lo'] < S < piece['S_hi']:
                    hits.append((piece, None))
                continue
            s_curve = piece['s']
            if piece['broken']:
                if piece['range'][0] < S <= piece['range'][1]:
                    hits.append((piece, None))
                continue
            if not s_curve.min() <= S <= s_curve.max():
                continue
            above = s_curve >= S
            crossings = np.flatnonzero(above[1:] != above[:-1])
            if crossings.size == 0:
                crossings = np.array([max(int(np.flatnonzero(s_curve == S)[0]) - 1, 0)])
            hits += [(piece, int(i)) for i in crossings]
        if not hits:
            continue
        if len(hits) > 1:
            rows.append({'P': P, 's': S, 'T': np.nan, **nan_row, 'phase': 'multivalued',
                         'x': np.nan, 'k': k, 's_eos': np.nan, 'kind': 'multivalued'})
            continue
        piece, i = hits[0]
        if piece['kind'] == 'band':
            x = (S - piece['S_lo']) / (piece['S_hi'] - piece['S_lo'])
            a, b = piece['state_lo'], piece['state_hi']
            row = dict(nan_row)
            row['rho'] = 1.0 / ((1 - x) / a['rho'] + x / b['rho'])
            row['u'] = (1 - x) * a['u'] + x * b['u']
            row['nabla_ad'] = piece['nabla_ad']
            rows.append({'P': P, 's': S, 'T': piece['T_tr'], **row, 'phase': f"{piece['lo']}+{piece['hi']}",
                         'x': x, 'k': k, 's_eos': S, 'kind': 'band'})
            continue
        if piece['broken']:
            rows.append({'P': P, 's': S, 'T': np.nan, **nan_row, 'phase': 'failed',
                         'x': np.nan, 'k': k, 's_eos': np.nan, 'kind': 'failed'})
            continue
        T_curve, s_curve = piece['T'], piece['s']
        T, s_eos = _invert(piece['eos'], P, S, T_curve[i], T_curve[i + 1], s_curve[i], s_curve[i + 1],
                           T_curve[max(i - 1, 0)], T_curve[min(i + 2, T_curve.size - 1)])
        # A field that opens and closes inside one sample interval (A to B to A) is not seen by the run search
        if not np.isfinite(T) or (material.bands and material.phase(P, T) != piece['label']):
            rows.append({'P': P, 's': S, 'T': np.nan, **nan_row, 'phase': 'failed',
                         'x': np.nan, 'k': k, 's_eos': np.nan, 'kind': 'failed'})
            continue
        state = _state(material, piece['eos'], P, T, extras)
        if material.nabla_from_entropy:
            state['nabla_ad'] = _isentropic_gradient(piece['eos'], P, T)
        label = material.phase(P, T) if not material.bands else piece['label']
        rows.append({'P': P, 's': S, 'T': T, **state, 'phase': label,
                     'x': np.nan, 'k': k, 's_eos': s_eos, 'kind': 'phase'})
    return rows


_WORKER = {}


def _init_worker(name, water_table):
    _WORKER['material'] = Material(name, water_table)


def _work(args):
    P, T_nodes, s_nodes, labels, S_nodes = args
    return invert_isobar(_WORKER['material'], P, T_nodes, s_nodes, labels, S_nodes)


def read_pt_table(path):
    """Isobars of a PALEOS P-T table: (P_rows, T_axis, s[P, T], phase[P, T]), NaN entropy and '' phase where the table has no row."""
    import pandas as pd
    df = pd.read_csv(path, comment='#', sep=r'\s+', header=None, usecols=[0, 1, 4, 9],
                     names=['P', 'T', 's', 'phase'], dtype={'phase': str})
    lp, lt = np.log10(df['P'].to_numpy()), np.log10(df['T'].to_numpy())
    P_rows, ip = np.unique(np.round(lp, 9), return_inverse=True)
    T_axis, it = np.unique(np.round(lt, 9), return_inverse=True)
    s = np.full((P_rows.size, T_axis.size), np.nan)
    phase = np.full((P_rows.size, T_axis.size), '', dtype=object)
    s[ip, it] = df['s'].to_numpy()
    phase[ip, it] = df['phase'].to_numpy()
    return 10.0 ** P_rows, 10.0 ** T_axis, s, phase


def iter_isobars(name, pt_table, axis, processes=1, water_table=None, rows_subset=None):
    """Rows of each isobar of the P-S table, one list per isobar in order of rising pressure, as the workers finish them.

    Parameters
    ----------
    name : str
        'iron', 'mgsio3', or 'water'.
    pt_table : str
        Path of the P-T table whose isobars seed the inversion. Its rows become the pressure rows of the P-S table.
    axis : EntropyAxis
    processes : int
        Worker processes, each with its own EoS instances.
    water_table : str, optional
        AQUA P-T table, for water.
    rows_subset : array_like of int, optional
        Indices of the isobars to invert, for tests and resolution studies.
    """
    P_rows, T_axis, s, phase = read_pt_table(pt_table)
    idx = np.arange(P_rows.size) if rows_subset is None else np.asarray(rows_subset)
    tasks = ((P_rows[i], T_axis, s[i], phase[i], axis.S) for i in idx)
    if processes == 1:
        _init_worker(name, water_table)
        for t in tasks:
            yield _work(t)
        return
    import multiprocessing as mp
    with mp.get_context('fork').Pool(processes, initializer=_init_worker, initargs=(name, water_table)) as pool:
        yield from pool.imap(_work, tasks, chunksize=1)


def build_rows(name, pt_table, axis, processes=1, water_table=None, rows_subset=None):
    """All rows of the P-S table of one material as a list of dicts (see iter_isobars for the arguments)."""
    return [r for rows in iter_isobars(name, pt_table, axis, processes, water_table, rows_subset) for r in rows]


CHECK_KEYS = ('P', 's', 'T', 'rho', 'u', 'cp', 'cv', 'alpha', 'nabla_ad', 'K_T', 'K_S', 'mu', 'x', 's_eos')


class ColumnStore:
    """Rows gathered as column arrays, the form paleos.checks takes for tables too large to hold as dicts."""

    def __init__(self):
        self._parts = {k: [] for k in CHECK_KEYS + ('k', 'phase', 'kind')}

    def add(self, rows):
        import sys
        for key in CHECK_KEYS:
            self._parts[key].append(np.array([r[key] for r in rows], dtype=float))
        self._parts['k'].append(np.array([r['k'] for r in rows], dtype=np.int32))
        for key in ('phase', 'kind'):
            self._parts[key].append(np.array([sys.intern(r[key]) for r in rows], dtype=object))

    def add_arrays(self, cols):
        """Append columns saved by arrays(), with the phase and kind labels as strings."""
        import sys
        for key, part in self._parts.items():
            col = cols[key]
            part.append(np.array([sys.intern(str(v)) for v in col], dtype=object) if key in ('phase', 'kind') else col)

    def arrays(self):
        return {k: np.concatenate(v) if v else np.array([]) for k, v in self._parts.items()}


def columns(material):
    """Column names of a P-S table, phase at index 9 as in the P-T tables."""
    head = ['P', 's', 'T', 'rho', 'u', 'cp', 'cv', 'alpha', 'nabla_ad', 'phase']
    return head + (list(WATER_EXTRAS) if material == 'water' else []) + ['K_T', 'K_S', 'mu', 'x']


def format_rows(rows, material):
    """Text lines of rows in the column order of the table, NaN for undefined values."""
    cols = columns(material)
    fmt = lambda v: "NaN".rjust(16) if not np.isfinite(v) else f"{v:.8e}"
    return [' '.join(str(r[c]) if c == 'phase' else fmt(r[c]) for c in cols) + '\n' for r in rows]


def write_table(path, header, rows, material):
    """Write the header and the rows in order of pressure, then entropy."""
    with open(path, 'w') as f:
        f.write(header)
        f.write('# ' + ' '.join(columns(material)) + '\n')
        f.writelines(format_rows(sorted(rows, key=lambda r: (r['P'], r['k'])), material))
