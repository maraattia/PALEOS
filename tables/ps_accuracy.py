"""
Accuracy of a PALEOS pressure-entropy table under the interpolation its header recommends.

    python ps_accuracy.py iron --ppd 150 --isobars 400 --per-isobar 10 --processes 12
    python ps_accuracy.py iron --branch solid --ppd 150

Control points are drawn uniformly in (log10 P, asinh(s / S0)) over the table's box, at pressures between its rows. The
true T and rho come from inverting the EoS on each control isobar, seeded by the EoS on the temperature nodes of the
P-T table. The table is interpolated bilinearly in (log10 P, asinh(s / S0)) from the four nodes around each point, and
points with a missing corner are left out. The report gives the median, 99th percentile, and maximum relative errors of
T and rho over all points, over the points inside a coexistence band, and over cells whose four corners do not share one
phase label.
"""

import argparse
import os

import numpy as np
import pandas as pd

from paleos.pressure_entropy import EntropyAxis, Material, invert_isobar, read_pt_table

HERE = os.path.dirname(os.path.abspath(__file__))
AXIS = {'iron': (4000.0, 0.0015), 'mgsio3': (3.0, 0.007), 'water': (2000.0, 0.005)}
_W = {}


def _init(name, water_table, T_axis, branch):
    _W['material'] = Material(name, water_table, branch=branch)
    _W['T'] = T_axis
    _W['branch'] = branch


def _truth(args):
    """Inverted rows at one control pressure, from a seed evaluated with the EoS on the P-T temperature nodes."""
    P, S = args
    material, T = _W['material'], _W['T']
    labels, s = [], []
    if _W['branch']:
        # The seed keeps to the extent of the branch table, where the EoS of the branch is tabulated
        from twophase_table import in_extent
        from paleos.iron_eos import T_melt_Fe
        from paleos.mgsio3_eos import T_melt_MgSiO3
        T_m = (T_melt_Fe if material.name == 'iron' else T_melt_MgSiO3)(P)
        T = T[[in_extent(_W['branch'], t, T_m) for t in T]]
    for t in T:
        label = material.phase(P, t)
        eos = material.eos(label)
        try:
            value = float(eos.specific_entropy(P, t))
        except Exception:
            value = np.nan
        if material.name == 'iron' and label == 'liquid' and np.isfinite(value) and not eos.in_scope(P, t):
            value = np.nan
        labels.append(label)
        s.append(value)
    return [(r['s'], r['T'], r['rho'], r['kind']) for r in invert_isobar(material, P, T, np.array(s), labels, S)
            if r['kind'] in ('phase', 'band')]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('material', choices=['iron', 'mgsio3', 'water'])
    ap.add_argument('--ppd', type=int, choices=[150, 600], default=150)
    ap.add_argument('--isobars', type=int, default=400)
    ap.add_argument('--per-isobar', type=int, default=10)
    ap.add_argument('--processes', type=int, default=os.cpu_count())
    ap.add_argument('--water-table')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--branch', choices=['solid', 'liquid'])
    args = ap.parse_args()
    suffix = '_highres' if args.ppd == 600 else ''
    stem = f"paleos_{args.material}_tables_{{}}_proteus_{args.branch}{suffix}.dat" if args.branch else f"paleos_{args.material}_eos_table_{{}}{suffix}.dat"
    folder = os.path.join(HERE, 'solid_liquid' if args.branch else 'full_phase')
    S0, du = AXIS[args.material]
    if args.ppd == 600:
        du /= 4

    P_pt, T_axis, s_pt, _ = read_pt_table(os.path.join(folder, stem.format('pt')))
    axis = EntropyAxis(S0, du, np.nanmin(s_pt), np.nanmax(s_pt))
    lp_rows = np.log10(P_pt)
    k0 = int(axis.k[0])

    # The table as dense grids of T, rho, and phase on (pressure row, entropy node)
    shape = (P_pt.size, len(axis))
    T_grid, rho_grid = np.full(shape, np.nan), np.full(shape, np.nan)
    ph_grid = np.full(shape, '', dtype=object)
    path = os.path.join(folder, stem.format('ps'))
    for chunk in pd.read_csv(path, comment='#', sep=r'\s+', header=None, usecols=[0, 1, 2, 3, 9],
                             names=['P', 's', 'T', 'rho', 'phase'], dtype={'phase': str}, chunksize=2_000_000):
        i = np.rint((np.log10(chunk['P'].to_numpy()) - lp_rows[0]) / (lp_rows[1] - lp_rows[0])).astype(int)
        k = np.rint(np.arcsinh(chunk['s'].to_numpy() / S0) / du).astype(int) - k0
        T_grid[i, k] = pd.to_numeric(chunk['T'], errors='coerce').to_numpy()
        rho_grid[i, k] = pd.to_numeric(chunk['rho'], errors='coerce').to_numpy()
        ph_grid[i, k] = chunk['phase'].to_numpy()

    rng = np.random.default_rng(args.seed)
    lp = rng.uniform(lp_rows[0], lp_rows[-1], args.isobars)
    u = axis.u
    tasks = [(10 ** x, axis.S0 * np.sinh(rng.uniform(u[0], u[-1], args.per_isobar))) for x in lp]
    import multiprocessing as mp
    with mp.get_context('fork').Pool(args.processes, initializer=_init, initargs=(args.material, args.water_table, T_axis, args.branch)) as pool:
        truths = pool.map(_truth, tasks, chunksize=1)

    err_T, err_rho, in_band, mixed = [], [], [], []
    for (P, _), rows in zip(tasks, truths):
        fi = (np.log10(P) - lp_rows[0]) / (lp_rows[1] - lp_rows[0])
        i = min(int(fi), P_pt.size - 2)
        wi = fi - i
        for S, T_true, rho_true, kind in rows:
            fk = np.arcsinh(S / S0) / du - k0
            k = min(int(fk), shape[1] - 2)
            wk = fk - k
            cell = (slice(i, i + 2), slice(k, k + 2))
            Tc, rc = T_grid[cell], rho_grid[cell]
            if not (np.isfinite(Tc).all() and np.isfinite(rc).all()):
                continue
            wts = np.array([[(1 - wi) * (1 - wk), (1 - wi) * wk], [wi * (1 - wk), wi * wk]])
            err_T.append(abs((wts * Tc).sum() - T_true) / T_true)
            err_rho.append(abs((wts * rc).sum() - rho_true) / rho_true)
            in_band.append(kind == 'band')
            mixed.append(len(set(ph_grid[cell].ravel())) > 1)
    err_T, err_rho, in_band, mixed = map(np.array, (err_T, err_rho, in_band, mixed))
    n_all = sum(len(r) for r in truths)
    print(f"{args.material} {args.ppd} ppd: {err_T.size} of {n_all} control points inside complete cells "
          f"({in_band.sum()} in bands, {mixed.sum()} in mixed cells)")
    for label, m in (('all', np.ones(err_T.size, bool)), ('bands', in_band), ('mixed cells', mixed)):
        if m.any():
            print(f"  {label:12s} T: median {np.median(err_T[m]):.1e}, p99 {np.percentile(err_T[m], 99):.1e}, max {err_T[m].max():.1e}"
                  f" | rho: median {np.median(err_rho[m]):.1e}, p99 {np.percentile(err_rho[m], 99):.1e}, max {err_rho[m].max():.1e}")


if __name__ == '__main__':
    main()
