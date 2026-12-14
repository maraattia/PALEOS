"""
Generate a PALEOS pressure-entropy table from the P-T table of the same material and resolution.

    python ps_table.py iron --ppd 150 --processes 12
    python ps_table.py water --ppd 150 --water-table /path/to/aqua_eos_pt_v1_0.dat

The P-T table must sit next to this script (or be given with --pt-table) and come from the same PALEOS commit, since its isobars seed the inversion and its rows become the pressure rows of the P-S table.
"""

import argparse
import datetime
import json
import os
import shutil
import subprocess

import numpy as np

from paleos.checks import check_ps_table
from paleos.pressure_entropy import ColumnStore, EntropyAxis, Material, columns, format_rows, iter_isobars, read_pt_table
from paleos.table_header import format_header

HERE = os.path.dirname(os.path.abspath(__file__))
CHUNK = 25  # isobars per checkpoint

# Entropy axis per material at 150 ppd, s_k = S0 sinh(k du); 600 ppd takes du / 4. Each matches the density
# accuracy of the P-T table of the same resolution, measured as for ERROR below.
AXIS = {'iron': (4000.0, 0.0015), 'mgsio3': (3.0, 0.007), 'water': (2000.0, 0.005)}
# Linear interpolation error along s of T and rho (median, 99th percentile of each), at 12,000 points of 40
# isobars drawn uniformly in log T and evaluated with the EoS, 14 December 2026
ERROR = {
    ('iron', 150): ('1e-5', '4e-5', '2e-7', '4e-6'), ('iron', 600): ('6e-7', '2e-6', '1e-8', '3e-7'),
    ('mgsio3', 150): ('9e-6', '4e-4', '2e-7', '1e-4'), ('mgsio3', 600): ('6e-7', '2e-5', '1e-8', '7e-6'),
    ('water', 150): ('3e-5', '1e-3', '1e-5', '8e-4'),
}

TITLE = {'iron': 'iron', 'mgsio3': 'MgSiO3', 'water': 'water'}
SUBSTANCE = {'iron': 'pure iron over the planetary core phase diagram',
             'mgsio3': 'MgSiO3 over the planetary mantle phase diagram',
             'water': 'H2O over the AQUA phase diagram'}

KNOWN_LIMITS = {
    'iron': [
        "Inherited from the P-T table: between 210 and 410 GPa the hcp properties blend Miozzi et al. (2020) and Hakim et al. (2018). T(P, s) follows the blended entropy there, and isentropes read from this table rise with pressure up to five times faster than nabla_ad gives.",
    ],
    'mgsio3': [
        "Inherited from the phase diagram: the three pyroxene boundaries meet pairwise near 6.50 GPa and 1100 K, not at one point. Between 6.502 and 6.513 GPa, LP-CEn returns above HP-CEn on heating with a drop in s, and a node with an entropy in that range is 'multivalued'.",
    ],
    'water': [
        "nabla_ad is the AQUA column of the P-T table. T(P, s) follows the corrected entropy, so isentropes read from this table can depart from nabla_ad wherever the P-T table lists s and nabla_ad as inconsistent.",
        "Where AQUA's entropy falls on heating (between 16 and 27 GPa near 850 K) an entropy is reached more than once along the isobar, and the node is 'multivalued'. Above 316 GPa below 300 K, s does not change with T, and the isobar starts at the entropy of 300 K.",
        "cp, cv, alpha, and the moduli carry every limit listed in the header of the P-T table.",
    ],
}


def wrap_list(prefix, items, width=75):
    """Code lines of a Python list literal, broken between items to stay within the header width."""
    lines, cur = [], prefix + '['
    for i, item in enumerate(items):
        piece = repr(item) + (']' if i == len(items) - 1 else ',')
        if len(cur) + 1 + len(piece) > width and cur.strip() not in (prefix.strip() + '[',):
            lines.append(cur)
            cur = ' ' * (len(prefix) + 1) + piece
        else:
            cur += ('' if cur.endswith('[') else ' ') + piece
    return lines + [cur]


def phase_codes(labels):
    """Phase labels present in the table, single phases first."""
    labels = sorted(labels)
    single = [l for l in labels if '+' not in l and l != 'multivalued']
    bands = [l for l in labels if '+' in l]
    codes = [(l, "single phase, as in the P-T table") for l in single]
    if bands:
        codes.append(('A+B', "coexistence band of phases A and B at T = T_tr(P), with B the high-entropy phase. "
                             "Bands present: " + ', '.join(f"`{b}`" for b in bands) + '.'))
    if 'multivalued' in labels:
        codes.append(('multivalued', "the isobar reaches this entropy more than once; every quantity is NaN"))
    return codes


def commit_id():
    return subprocess.run(['git', 'describe', '--always', '--dirty', '--abbrev=7'], cwd=HERE,
                          capture_output=True, text=True, check=True).stdout.strip()


def header(args, axis, labels, n_rows, pt_table, n_P):
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    commit = commit_id()
    cols = columns(args.material)
    units = {'P': "Pressure [Pa]", 's': "Specific entropy [J/(kg·K)], the node value", 'T': "Temperature [K]",
             'rho': "Density [kg/m³]", 'u': "Specific internal energy [J/kg]",
             'cp': "Isobaric heat capacity [J/(kg·K)]", 'cv': "Isochoric heat capacity [J/(kg·K)]",
             'alpha': "Thermal expansion coefficient [K⁻¹]",
             'nabla_ad': "Adiabatic gradient `(d ln T / d ln P)_S` [dimensionless]",
             'phase': "Phase identifier (see phase codes)", 'mmw': "Mean molecular weight [kg/mol]",
             'x_ion': "Ionization fraction [dimensionless]", 'x_d': "Dissociation fraction [dimensionless]",
             'K_T': "Isothermal bulk modulus [Pa]", 'K_S': "Adiabatic bulk modulus [Pa]",
             'mu': "Unrelaxed (infinite-frequency) shear modulus [Pa]",
             'x': "Mass fraction of the high-entropy phase in a coexistence band, NaN outside bands"}
    top = [('Release', args.release), ('Release DOI', args.release_doi),
           ('Reference', "Attia et al. (2026), A&A 713, A225"), ('Article DOI', "10.1051/0004-6361/202660790"),
           ('Code', f"https://github.com/maraattia/PALEOS, commit {commit}")]
    T_med, T_p99, r_med, r_p99 = ERROR.get((args.material, args.ppd), ('?',) * 4)
    usage = [('code', line) for line in [
        "import numpy as np",
        "from scipy.interpolate import RegularGridInterpolator",
        "",
        *wrap_list('cols = ', cols),
        f"path = '{os.path.basename(args.output)}'",
        "data = np.genfromtxt(path, names=cols, dtype=None, encoding='utf-8')",
        "",
        "# Rebuild the regular grid in (log10 P, u = asinh(s / S0)), NaN where no row",
        f"S0, du, k_min = {axis.S0!r}, {axis.du!r}, {int(axis.k[0])}",
        f"n_P, n_S = {n_P}, {len(axis)}",
        f"log_P = np.linspace(np.log10({10 ** 5:.8e}), np.log10({1e14:.8e}), n_P)" if args.material != 'water'
        else f"log_P = np.linspace(np.log10({1e-1:.8e}), np.log10({1e14:.8e}), n_P)",
        "u = (k_min + np.arange(n_S)) * du",
        "i = np.rint((np.log10(data['P']) - log_P[0]) / (log_P[1] - log_P[0]))",
        "k = np.rint(np.arcsinh(data['s'] / S0) / du) - k_min",
        "T = np.full((n_P, n_S), np.nan)",
        "T[i.astype(int), k.astype(int)] = data['T']",
        "",
        "interp_T = RegularGridInterpolator((log_P, u), T)",
        "P_q, s_q = 100e9, 2000.0  # 100 GPa, 2000 J/(kg K)",
        "T_q = interp_T([[np.log10(P_q), np.arcsinh(s_q / S0)]])[0]",
    ]]
    return format_header(f"PALEOS {TITLE[args.material]} equation of state pressure-entropy table", top, [
        ('Description', [f"Temperature, thermodynamic properties, and elastic moduli of {SUBSTANCE[args.material]} as functions of pressure and specific entropy, for interpolation in planetary interior and evolution models. Each isobar of the P-T table is inverted for T(P, s) with the PALEOS equation of state."]),
        ('Generation', [
            ('Generated', timestamp),
            ('Source', f"`{os.path.basename(pt_table)}` of the same release, whose isobars are the pressure rows"),
            ('Pressure', f"{args.ppd} points per decade, log-uniform"),
            ('Entropy', f"`s_k = S0 sinh(k du)` with `S0 = {axis.S0:g} J/(kg·K)`, `du = {axis.du:g}`, integer k from {int(axis.k[0])} to {int(axis.k[-1])}"),
            ('Grid size', f"{n_P} x {len(axis)} = {n_P * len(axis):,} points `({n_rows:,} written)`"),
        ]),
        ('Domain', [
            ('Pressure', "that of the source table"),
            ('Entropy', f"[{axis.S[0]:.8e}, {axis.S[-1]:.8e}] J/(kg·K)"),
            ('-', "Along each isobar the table spans the entropies of the source table's temperature range. Nodes outside it, and inside the omitted regions of the source table, have no row."),
        ]),
        ('Columns', [(f"{i:>2}  {c}", units[c]) for i, c in enumerate(cols, start=1)]),
        ('Phase codes', phase_codes(labels)),
        ('Sources', [('EoS', f"as in the header of `{os.path.basename(pt_table)}`")]),
        ('Interpolation notes', [
            ('-', "Interpolate bilinearly in `(log10 P, asinh(s / S0))`."),
            ('-', "In a coexistence band T is the transition temperature, rho and u follow the lever rule in x, nabla_ad is the slope `d ln T_tr / d ln P` of the boundary, and cp, cv, alpha, K_T, K_S, and mu are NaN."),
            ('-', f"Linear interpolation of T along s differs from the EoS by a median relative error of {T_med} and a 99th percentile of {T_p99}, and that of rho by {r_med} and {r_p99}, measured at 12,000 points of 40 isobars drawn uniformly in log T. Errors are largest below about 500 K and across bands and phase boundaries."),
        ]),
        ('Known limits', [('-', t) for t in KNOWN_LIMITS[args.material]]),
        ('Usage example (Python)', usage),
    ])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('material', choices=['iron', 'mgsio3', 'water'])
    ap.add_argument('--ppd', type=int, choices=[150, 600], default=150)
    ap.add_argument('--pt-table')
    ap.add_argument('--output')
    ap.add_argument('--water-table')
    ap.add_argument('--processes', type=int, default=os.cpu_count())
    ap.add_argument('--release', default="PALEOS EoS tables v2.0.0")
    ap.add_argument('--release-doi', default="10.5281/zenodo.24929219 (all versions: 10.5281/zenodo.19000315)")
    args = ap.parse_args()
    suffix = '_highres' if args.ppd == 600 else ''
    pt_table = args.pt_table or os.path.join(HERE, f"paleos_{args.material}_eos_table_pt{suffix}.dat")
    args.output = args.output or os.path.join(HERE, f"paleos_{args.material}_eos_table_ps{suffix}.dat")

    S0, du = AXIS[args.material]
    if args.ppd == 600:
        du = du / 4
    P_rows, _, s, _ = read_pt_table(pt_table)
    axis = EntropyAxis(S0, du, np.nanmin(s), np.nanmax(s))
    print(f"{args.material}: {P_rows.size} isobars x {len(axis)} entropy nodes, {args.processes} processes", flush=True)

    # Every CHUNK isobars, the text lines and the check columns go to <output>.parts, so a stopped run resumes
    # where it stopped and a 600 ppd table fits in memory
    parts = args.output + '.parts'
    stat = os.stat(pt_table)
    meta = {'material': args.material, 'ppd': args.ppd, 'S0': axis.S0, 'du': axis.du, 'k': [int(axis.k[0]), int(axis.k[-1])],
            'pt_table': os.path.basename(pt_table), 'pt_size': stat.st_size, 'pt_mtime': stat.st_mtime, 'commit': commit_id()}
    if os.path.isdir(parts):
        with open(os.path.join(parts, 'meta.json')) as f:
            if json.load(f) != meta:
                raise SystemExit(f"{parts} holds a run with other settings, source table, or code; delete it to start over")
    else:
        os.makedirs(parts)
        with open(os.path.join(parts, 'meta.json'), 'w') as f:
            json.dump(meta, f)
    chunk_path = lambda c, ext: os.path.join(parts, f"chunk_{c:05d}.{ext}")
    chunks = [list(range(i, min(i + CHUNK, P_rows.size))) for i in range(0, P_rows.size, CHUNK)]
    done = {c for c in range(len(chunks)) if os.path.isfile(chunk_path(c, 'npz')) and os.path.isfile(chunk_path(c, 'txt'))}
    pending = [i for c, idx in enumerate(chunks) if c not in done for i in idx]
    print(f"{len(done)} of {len(chunks)} chunks already done, {len(pending)} isobars to go", flush=True)

    def save(c, rows):
        store = ColumnStore()
        store.add(rows)
        cols = {k: (v.astype(str) if k in ('phase', 'kind') else v) for k, v in store.arrays().items()}
        np.savez(chunk_path(c, 'tmp.npz'), **cols)
        with open(chunk_path(c, 'tmp.txt'), 'w') as f:
            f.writelines(format_rows([r for r in rows if r['kind'] != 'failed'], args.material))
        os.replace(chunk_path(c, 'tmp.txt'), chunk_path(c, 'txt'))
        os.replace(chunk_path(c, 'tmp.npz'), chunk_path(c, 'npz'))

    chunk_of = {i: c for c, idx in enumerate(chunks) for i in idx}
    buffer, n_seen = [], 0
    for i, rows in zip(pending, iter_isobars(args.material, pt_table, axis, args.processes, args.water_table, rows_subset=pending)):
        buffer += rows
        n_seen += 1
        c = chunk_of[i]
        if i == chunks[c][-1]:
            save(c, buffer)
            buffer = []
            print(f"  chunk {c + 1}/{len(chunks)} saved ({n_seen}/{len(pending)} isobars this run)", flush=True)

    store, labels = ColumnStore(), set()
    for c in range(len(chunks)):
        with np.load(chunk_path(c, 'npz')) as z:
            cols = {k: z[k] for k in z.files}
        store.add_arrays(cols)
        labels |= set(np.unique(cols['phase'][cols['kind'] != 'failed']).tolist())
    arrays = store.arrays()
    n_rows = int(np.sum(arrays['kind'] != 'failed'))

    exempt = None
    if args.material == 'iron':
        hcp = Material('iron')._map['solid-epsilon']
        exempt = lambda c: (np.fromiter(('epsilon' in p for p in c['phase']), bool, len(c['phase']))
                            & (hcp.P_low <= c['P']) & (c['P'] <= hcp.P_high))
    allow = None
    if args.material == 'mgsio3':
        # The three pyroxene boundaries meet pairwise between 6.4995 and 6.5137 GPa (see the known limits)
        allow = lambda c: (6.4995e9 <= c['P']) & (c['P'] <= 6.5137e9)
    check_ps_table(arrays, os.path.basename(args.output), strict=args.material != 'water', exempt=exempt,
                   allow_multivalued=allow)
    del arrays, store
    with open(args.output + '.tmp', 'w') as f:
        f.write(header(args, axis, labels, n_rows, pt_table, P_rows.size))
        f.write('# ' + ' '.join(columns(args.material)) + '\n')
        for c in range(len(chunks)):
            with open(chunk_path(c, 'txt')) as b:
                shutil.copyfileobj(b, f, 1 << 24)
    os.replace(args.output + '.tmp', args.output)
    shutil.rmtree(parts)
    print(f"Wrote {args.output} ({os.path.getsize(args.output) / 1e6:.1f} MB)")


if __name__ == '__main__':
    main()
