"""
Generate a PALEOS pressure-entropy table from the P-T table of the same material and resolution.

    python ps_table.py iron --ppd 150 --processes 12
    python ps_table.py water --ppd 150 --water-table /path/to/aqua_eos_pt_v1_0.dat
    python ps_table.py mgsio3 --branch liquid --ppd 150

The P-T table must sit in full_phase/ next to this script, or in solid_liquid/ with --branch (or be given with --pt-table), and come from the same EoS code (no change to the EoS modules between the two), since its isobars seed the inversion and its rows become the pressure rows of the P-S table.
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

# Entropy axis per material at 150 ppd, s_k = S0 sinh(k du), and du / 4 at 600 ppd. Each is at least as accurate in
# density as the P-T table of the same resolution (ps_accuracy.py).
AXIS = {'iron': (4000.0, 0.0015), 'mgsio3': (3.0, 0.007), 'water': (2000.0, 0.005)}
# Bilinear interpolation error in (log10 P, asinh(s / S0)) against the EoS, from ps_accuracy.py at 4000 control points
# drawn uniformly over each table (14 and 15 December 2026): points inside complete cells, then (median, p99, max) of
# the relative error of T and of rho
ERROR = {
    ('iron', 150): (2559, ('1e-5', '1e-4', '2e-3'), ('1e-6', '1e-5', '3e-3')),
    ('iron', 600): (2567, ('2e-6', '2e-5', '4e-4'), ('1e-6', '8e-6', '1e-3')),
    ('mgsio3', 150): (2394, ('4e-6', '1e-4', '3e-3'), ('2e-6', '5e-5', '9e-3')),
    ('mgsio3', 600): (2400, ('4e-6', '1e-5', '5e-4'), ('3e-6', '9e-6', '2e-4')),
    ('water', 150): (1985, ('6e-6', '2e-3', '2e-2'), ('1e-5', '4e-2', '6e-1')),
}
# The same for the separate solid and liquid tables, keyed (material, ppd, branch), from ps_accuracy.py --branch (15 December 2026)
BRANCH_ERROR = {
    ('iron', 150, 'solid'): (2528, ('1e-5', '8e-5', '1e-2'), ('1e-6', '6e-6', '2e-3')),
    ('iron', 150, 'liquid'): (2175, ('2e-5', '4e-5', '5e-5'), ('2e-6', '6e-6', '1e-5')),
    ('mgsio3', 150, 'solid'): (2308, ('4e-6', '4e-5', '8e-4'), ('2e-6', '5e-6', '4e-4')),
    ('mgsio3', 150, 'liquid'): (2514, ('1e-5', '2e-4', '6e-4'), ('1e-6', '1e-4', '3e-4')),
    ('iron', 600, 'solid'): (2534, ('2e-6', '2e-5', '4e-4'), ('1e-6', '8e-6', '3e-4')),
    ('iron', 600, 'liquid'): (2200, ('2e-6', '1e-5', '1e-5'), ('7e-7', '7e-6', '8e-6')),
    ('mgsio3', 600, 'solid'): (2314, ('4e-6', '8e-6', '2e-4'), ('3e-6', '8e-6', '2e-4')),
    ('mgsio3', 600, 'liquid'): (2528, ('1e-6', '2e-5', '3e-5'), ('5e-7', '1e-5', '4e-5')),
}

TITLE = {'iron': 'iron', 'mgsio3': 'MgSiO3', 'water': 'water'}
SUBSTANCE = {'iron': 'pure iron over the planetary core phase diagram',
             'mgsio3': 'MgSiO3 over the planetary mantle phase diagram',
             'water': 'H2O over the AQUA phase diagram'}

INHERITED = "Every limit listed in the header of the P-T table applies to the quantities of this table."
KNOWN_LIMITS = {
    'iron': [
        "Between 210 and 410 GPa the hcp properties blend Miozzi et al. (2020) and Hakim et al. (2018). T(P, s) follows the blended entropy, and the slope of an isentrope read from this table departs from nabla_ad in both directions: up to about 20 times larger below 300 K, up to about 5 times above 1000 K, and down to 0.04 times near melting.",
        "The phase boundaries are fits from the literature, not crossings of the Gibbs energies of the two phases. Across a band the change of u + P v therefore differs from T_tr times the change of s. For melting the factor is 2.4 to 3.0 below 10 GPa, 1.0 to 2.4 up to 98.5 GPa, 0.8 to 1.1 up to 1 TPa, and up to 4.6 above. It is 1.3 to 3.2 for the alpha-epsilon band, 2.3 at most above 300 K, and 0.55 to 1.3 for the epsilon-gamma band. For the same reason nabla_ad in a band, the slope of the boundary, differs from the Clausius-Clapeyron slope of the two phases, which has the opposite sign on the melting curve below 98.5 GPa.",
        "On the melting curve liquid iron (Luo et al. 2024) is denser than the solid from 1 bar to the 98.5 GPa triple point, by 7.4% at 1 bar and 2.5% at 80 GPa, and rho rises with s across the melting band there.",
        INHERITED,
    ],
    'mgsio3': [
        "The three pyroxene boundaries meet pairwise near 6.50 GPa and 1100 K, not at one point. On isobars between 6.502 and 6.513 GPa LP-CEn returns above HP-CEn on heating with a drop in s, and a node whose entropy the isobar reaches twice is 'multivalued'.",
        "The pyroxenes give way to bridgmanite at 12 GPa at every temperature, a line that opens no band. Between the two pressure rows around 12 GPa, T at fixed s jumps by up to 46% and rho by up to 20%, and interpolation across them does not represent the EoS.",
        "The melting curve is a fit from the literature, not a crossing of the Gibbs energies of the two phases. Across the melting band the change of u + P v differs from T_tr times the change of s by a factor of 0.7 to 1.3 up to 1 TPa. Above, the factor falls through zero at 4.2 TPa, where u + P v of the liquid drops below that of the solid, to -36 at 100 TPa. nabla_ad in a band, the slope of the boundary, differs from the Clausius-Clapeyron slope of the two phases, which has the opposite sign above 0.79 TPa, where the liquid is denser than post-perovskite on the curve.",
        INHERITED,
    ],
    'water': [
        "nabla_ad is `(d ln T / d ln P)_s` of the corrected entropy, consistent with T(P, s). It is not the AQUA column of the P-T table, from which it differs by more than a factor of 2, or in sign, at about a quarter of the nodes, and it does not equal `P alpha / (rho cp)` with the AQUA alpha and cp. It is NaN at 847 nodes where s does not rise with T across its difference stencil.",
        "AQUA spreads each first-order transition over one of its own cells, and this table follows it. At 1 bar, 164 nodes between 360 and 383 K span the entropy of boiling, and rho falls continuously from 967 to 0.6 kg/m³ across them, far from the two-phase lever rule.",
        "Where AQUA's entropy falls on heating, between 16 and 27 GPa near 850 K, an entropy is reached more than once along the isobar and the node is 'multivalued'.",
        "Above 631 GPa and below 295 K, AQUA holds the Mazevet et al. (2019) fit at its 300 K values, s does not change with T, and the isobar starts at the entropy of that hold. Between 316 and 631 GPa the blend with French & Redmer (2015) keeps s rising with T.",
        INHERITED,
    ],
}
SUPERHEATED = "Above T_m(P) the solid is superheated, a metastable state that the EoS of each phase continues without calibration there."
SUPERCOOLED = "Below T_m(P) the liquid is supercooled, a metastable state that the liquid EoS continues without calibration there."
BRANCH_SUBSTANCE = {
    ('iron', 'solid'): "solid iron, continued above its melting curve in the phase stable just below T_m(P)",
    ('iron', 'liquid'): "liquid iron, continued below its melting curve",
    ('mgsio3', 'solid'): "solid MgSiO3, continued above its melting curve in the phase stable just below T_m(P)",
    ('mgsio3', 'liquid'): "liquid MgSiO3, continued below its melting curve",
}
BRANCH_LIMITS = {
    ('iron', 'solid'): [
        "Between 210 and 410 GPa the hcp properties blend Miozzi et al. (2020) and Hakim et al. (2018). T(P, s) follows the blended entropy, and the slope of an isentrope read from this table departs from nabla_ad: up to about 20 times larger below 300 K, up to about 5 times above 1000 K, and down to 0.04 times just below melting. Above melting the slope turns negative, down to -0.8 times nabla_ad at `1.2 T_m` near 280 GPa: there an isentrope cools on compression.",
        "The solid-solid boundaries are fits from the literature, not crossings of the Gibbs energies of the two phases. Across a band the change of u + P v therefore differs from T_tr times the change of s, by a factor of 1.3 to 3.2 for the alpha-epsilon band, 2.3 at most above 300 K, and 0.55 to 1.3 for the epsilon-gamma band. For the same reason nabla_ad in a band, the slope of the boundary, differs from the Clausius-Clapeyron slope of the two phases.",
        SUPERHEATED, INHERITED],
    ('iron', 'liquid'): [SUPERCOOLED, INHERITED],
    ('mgsio3', 'solid'): [KNOWN_LIMITS['mgsio3'][0], KNOWN_LIMITS['mgsio3'][1], SUPERHEATED, INHERITED],
    ('mgsio3', 'liquid'): [SUPERCOOLED, INHERITED],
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
        codes.append(('multivalued', "the isobar reaches this entropy more than once, and every quantity is NaN"))
    return codes


def code_digest():
    """SHA-256 of the package sources and this script, so a resumed run refuses chunks from other code, committed or not."""
    import glob
    import hashlib
    h = hashlib.sha256()
    for path in sorted(glob.glob(os.path.join(HERE, '..', 'paleos', '*.py'))) + [os.path.abspath(__file__)]:
        with open(path, 'rb') as f:
            h.update(f.read())
    return h.hexdigest()


def file_identity(path):
    if not path:
        return None
    st = os.stat(path)
    return [os.path.abspath(path), st.st_size, st.st_mtime]


def commit_id():
    return subprocess.run(['git', 'describe', '--always', '--dirty', '--abbrev=7'], cwd=HERE,
                          capture_output=True, text=True, check=True).stdout.strip()


def labels_have_bands(labels):
    return any('+' in l for l in labels)


def header(args, axis, labels, n_rows, pt_table, n_P, commit, timestamp=None):
    timestamp = timestamp or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    cols = columns(args.material)
    units = {'P': "Pressure [Pa]", 's': "Specific entropy [J/(kg·K)], the node value", 'T': "Temperature [K]",
             'rho': "Density [kg/m³]", 'u': "Specific internal energy [J/kg]",
             'cp': "Isobaric heat capacity [J/(kg·K)]", 'cv': "Isochoric heat capacity [J/(kg·K)]",
             'alpha': "Thermal expansion coefficient [K⁻¹]",
             'nabla_ad': "Adiabatic gradient `(d ln T / d ln P)_S` [dimensionless]" + (", from the corrected entropy" if args.material == 'water' else ""),
             'phase': "Phase identifier (see phase codes)", 'mmw': "Mean molecular weight [kg/mol]",
             'x_ion': "Ionization fraction [dimensionless]", 'x_d': "Dissociation fraction [dimensionless]",
             'K_T': "Isothermal bulk modulus [Pa]", 'K_S': "Adiabatic bulk modulus [Pa]",
             'mu': "Unrelaxed (infinite-frequency) shear modulus [Pa]",
             'x': "Mass fraction of the high-entropy phase in a coexistence band, NaN outside bands" if args.material != 'water'
             else "NaN in every row, since water has no coexistence bands"}
    top = [('Release', args.release), ('Release DOI', args.release_doi),
           ('Reference', "Attia et al. (2026), A&A 713, A225"), ('Article DOI', "10.1051/0004-6361/202660790"),
           ('Code', f"https://github.com/maraattia/PALEOS, commit {commit}")]
    branch = args.branch
    error = BRANCH_ERROR.get((args.material, args.ppd, branch)) if branch else ERROR[(args.material, args.ppd)]
    usage = [('code', line) for line in [
        "import numpy as np",
        "import pandas as pd",
        "from scipy.interpolate import RegularGridInterpolator",
        "",
        *wrap_list('cols = ', cols),
        f"path = '{os.path.basename(args.output)}'",
        "# Three columns as float64: the 600 ppd tables do not fit in memory whole",
        "data = pd.read_csv(path, comment='#', sep=r'\\s+', header=None, names=cols,",
        "                   usecols=['P', 's', 'T'], dtype=float)",
        "",
        "# Regular grid in (log10 P, u = asinh(s / S0)), NaN where no row",
        f"S0, du, k_min = {axis.S0!r}, {axis.du!r}, {int(axis.k[0])}",
        f"n_P, n_S = {n_P}, {len(axis)}",
        f"log_P = np.linspace(np.log10({1e-1 if args.material == 'water' else 1e5:.8e}),",
        f"                    np.log10({1e14:.8e}), n_P)",
        "u = (k_min + np.arange(n_S)) * du",
        "i = np.rint((np.log10(data['P']) - log_P[0]) / (log_P[1] - log_P[0]))",
        "k = np.rint(np.arcsinh(data['s'] / S0) / du) - k_min",
        "T = np.full((n_P, n_S), np.nan)",
        "T[i.astype(int), k.astype(int)] = data['T'].to_numpy()",
        "",
        "interp_T = RegularGridInterpolator((log_P, u), T)",
        "P_q, s_q = 100e9, 1000.0  # 100 GPa, 1000 J/(kg K)",
        "T_q = interp_T([[np.log10(P_q), np.arcsinh(s_q / S0)]])[0]",
    ]]
    title = f"PALEOS {branch + ' ' if branch else ''}{TITLE[args.material]} equation of state pressure-entropy table"
    what = BRANCH_SUBSTANCE[(args.material, branch)] if branch else SUBSTANCE[args.material]
    notes = [('-', "Interpolate bilinearly in `(log10 P, asinh(s / S0))`.")]
    if args.material != 'water' and labels_have_bands(labels):
        notes.append(('-', "In a coexistence band T is the transition temperature, 1/rho and u follow the lever rule in x, nabla_ad is the slope `d ln T_tr / d ln P` of the boundary, and cp, cv, alpha, K_T, K_S, and mu are NaN. Across a band edge T, rho, and u keep their values and change slope, and the quantities that are NaN in the band make an interpolated value NaN in any cell that touches the band."))
    if error:
        n_err, (T_med, T_p99, T_max), (r_med, r_p99, r_max) = error
        notes.append(('-', f"Bilinear interpolation differs from the EoS by a median relative error of {T_med} in T and {r_med} in rho, a 99th percentile of {T_p99} and {r_p99}, and a maximum of {T_max} and {r_max}, measured at {n_err:,} control points drawn uniformly in `(log10 P, asinh(s / S0))` with `ps_accuracy.py`. " + ("The largest errors are across the transitions that AQUA spreads over one of its cells, where rho can be off by more than half." if args.material == 'water' else "The largest errors are in cells that hold a band edge or a phase boundary.")))
    else:
        print("WARNING: no measured interpolation error for this table, the header leaves it out")
    limits = BRANCH_LIMITS[(args.material, branch)] if branch else KNOWN_LIMITS[args.material]
    return format_header(title, top, [
        ('Description', [f"Temperature, thermodynamic properties, and elastic moduli of {what}{',' if branch else ''} as functions of pressure and specific entropy, for interpolation in planetary interior and evolution models. Each isobar of the P-T table is inverted for T(P, s) with the PALEOS equation of state."]),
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
        ('Interpolation notes', notes),
        ('Known limits', [('-', t) for t in limits]),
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
    ap.add_argument('--branch', choices=['solid', 'liquid'],
                    help="iron and MgSiO3: invert the separate solid or liquid table of twophase_table.py")
    ap.add_argument('--release')
    ap.add_argument('--release-doi')
    ap.add_argument('--rewrite-header', action='store_true',
                    help="rebuild the header of an existing table, keeping its rows, generation time, and commit")
    args = ap.parse_args()
    if args.branch and args.material == 'water':
        ap.error("water has no solid and liquid tables")
    if args.branch:
        from twophase_table import RELEASE, RELEASE_DOI
        args.release, args.release_doi = args.release or RELEASE, args.release_doi or RELEASE_DOI
    else:
        args.release = args.release or "PALEOS EoS tables v2.0.0"
        args.release_doi = args.release_doi or "10.5281/zenodo.24929219 (all versions: 10.5281/zenodo.19000315)"
    suffix = '_highres' if args.ppd == 600 else ''
    if args.branch:
        pt_table = args.pt_table or os.path.join(HERE, 'solid_liquid', f"paleos_{args.material}_tables_pt_proteus_{args.branch}{suffix}.dat")
        args.output = args.output or os.path.join(HERE, 'solid_liquid', f"paleos_{args.material}_tables_ps_proteus_{args.branch}{suffix}.dat")
    else:
        pt_table = args.pt_table or os.path.join(HERE, 'full_phase', f"paleos_{args.material}_eos_table_pt{suffix}.dat")
        args.output = args.output or os.path.join(HERE, 'full_phase', f"paleos_{args.material}_eos_table_ps{suffix}.dat")

    S0, du = AXIS[args.material]
    if args.ppd == 600:
        du = du / 4
    P_rows, _, s, _ = read_pt_table(pt_table)
    axis = EntropyAxis(S0, du, np.nanmin(s), np.nanmax(s))
    if args.rewrite_header:
        return rewrite_header(args, axis, pt_table, P_rows.size)
    print(f"{args.material}{' ' + args.branch if args.branch else ''}: {P_rows.size} isobars x {len(axis)} entropy nodes, {args.processes} processes", flush=True)

    # The header names the code a run starts with, whatever the tree holds when it ends
    commit = commit_id()

    # Every CHUNK isobars, the text lines and the check columns go to <output>.parts, so a stopped run resumes
    # where it stopped and a 600 ppd table fits in memory
    parts = args.output + '.parts'
    stat = os.stat(pt_table)
    meta = {'material': args.material, 'ppd': args.ppd, 'S0': axis.S0, 'du': axis.du, 'k': [int(axis.k[0]), int(axis.k[-1])],
            'pt_table': os.path.basename(pt_table), 'pt_size': stat.st_size, 'pt_mtime': stat.st_mtime, 'commit': commit,
            'code': code_digest(), 'chunk': CHUNK, 'water_table': file_identity(args.water_table), 'branch': args.branch}
    if os.path.isdir(parts):
        with open(os.path.join(parts, 'meta.json')) as f:
            if json.load(f) != meta:
                raise SystemExit(f"{parts} holds a run with other settings, source table, or code. Delete it to start over.")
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
    for i, rows in zip(pending, iter_isobars(args.material, pt_table, axis, args.processes, args.water_table, rows_subset=pending,
                                                    branch=args.branch)):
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
    if args.material == 'iron' and args.branch != 'liquid':
        hcp = Material('iron')._map['solid-epsilon']
        exempt = lambda c: (np.fromiter(('epsilon' in p for p in c['phase']), bool, len(c['phase']))
                            & (hcp.P_low <= c['P']) & (c['P'] <= hcp.P_high))
    allow = None
    if args.material == 'mgsio3' and args.branch != 'liquid':
        # The three pyroxene boundaries meet pairwise between 6.4995 and 6.5137 GPa (see the known limits)
        allow = lambda c: (6.4995e9 <= c['P']) & (c['P'] <= 6.5137e9)
    # A table of a few isobars (tasks with --pt-table) is checked in runs of consecutive rows, so no stencil spans a gap
    lp = np.log10(P_rows)
    cuts = np.flatnonzero(np.diff(lp) > 1.5 / args.ppd) + 1
    for block in np.split(np.arange(P_rows.size), cuts):
        sel = np.isin(arrays['P'], P_rows[block])
        label = os.path.basename(args.output) + (f" near {P_rows[block[len(block) // 2]]:.3e} Pa" if cuts.size else '')
        check_ps_table({k: v[sel] for k, v in arrays.items()}, label, strict=args.material != 'water', exempt=exempt,
                       allow_multivalued=allow)
    del arrays, store
    with open(args.output + '.tmp', 'w') as f:
        f.write(header(args, axis, labels, n_rows, pt_table, P_rows.size, commit))
        f.write('# ' + ' '.join(columns(args.material)) + '\n')
        for c in range(len(chunks)):
            with open(chunk_path(c, 'txt')) as b:
                shutil.copyfileobj(b, f, 1 << 24)
    os.replace(args.output + '.tmp', args.output)
    shutil.rmtree(parts)
    print(f"Wrote {args.output} ({os.path.getsize(args.output) / 1e6:.1f} MB)")


def rewrite_header(args, axis, pt_table, n_P):
    """Replace the header of args.output with the current one, keeping the rows, the generation time, and the commit."""
    timestamp = commit = None
    with open(args.output) as f:
        for line in f:
            if not line.startswith('#'):
                break
            if line.startswith('#   Generated'):
                timestamp = line.split(':', 1)[1].strip()
            if line.startswith('# Code'):
                commit = line.rsplit('commit', 1)[1].strip()
    import pandas as pd
    labels, n_rows = set(), 0
    for chunk in pd.read_csv(args.output, comment='#', sep=r'\s+', header=None, usecols=[9], names=['phase'],
                             dtype=str, chunksize=2_000_000):
        labels |= set(chunk['phase'].unique())
        n_rows += len(chunk)
    with open(args.output) as f, open(args.output + '.tmp', 'w') as out:
        out.write(header(args, axis, labels, n_rows, pt_table, n_P, commit, timestamp))
        out.write('# ' + ' '.join(columns(args.material)) + '\n')
        for line in f:
            if not line.startswith('#'):
                out.write(line)
                shutil.copyfileobj(f, out, 1 << 24)
                break
    os.replace(args.output + '.tmp', args.output)
    print(f"Rewrote the header of {args.output} ({n_rows:,} rows)")


if __name__ == '__main__':
    main()
