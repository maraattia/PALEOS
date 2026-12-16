"""
Generate the separate solid and liquid P-T tables of iron or MgSiO3, and the melting curve between them.

    python twophase_table.py iron solid --ppd 150 --processes 12
    python twophase_table.py mgsio3 liquid --ppd 600 --processes 32
    python twophase_table.py iron melting --ppd 600

Both tables take the P and T nodes of the full-phase P-T table of the same resolution. The solid table holds the nodes from 100 K to 1.2 T_m(P), in the phase of get_<material>_solid_phase, which keeps the phase stable just below T_m(P) above melting. The liquid table holds the nodes from 0.5 T_m(P) to 1e5 K, in the liquid EoS. Where a branch is the stable phase, its rows equal those of the full-phase table.
"""

import argparse
import datetime
import glob
import hashlib
import json
import os
import shutil
import subprocess

import numpy as np

from paleos.checks import check_table_consistency
from paleos.table_header import format_header

HERE = os.path.dirname(os.path.abspath(__file__))
CHUNK = 25  # isobars per checkpoint
P_MIN, P_MAX, T_MIN, T_MAX = 1e5, 1e14, 100.0, 1e5
SOLID_MAX, LIQUID_MIN = 1.2, 0.5  # extents in units of T_m(P)
RELEASE = "PALEOS solid and liquid EoS tables v2.0.0"
RELEASE_DOI = "10.5281/zenodo.25242964 (all versions: 10.5281/zenodo.18924170)"
QUANTITIES = ('rho', 'u', 's', 'cp', 'cv', 'alpha', 'nabla_ad', 'K_T', 'K_S', 'mu')
METHODS = ('density', 'specific_internal_energy', 'specific_entropy', 'isobaric_heat_capacity', 'isochoric_heat_capacity',
           'thermal_expansion', 'adiabatic_gradient', 'isothermal_bulk_modulus', 'adiabatic_bulk_modulus', 'shear_modulus')
COLUMNS = ('P', 'T', 'rho', 'u', 's', 'cp', 'cv', 'alpha', 'nabla_ad', 'phase', 'K_T', 'K_S', 'mu')
UNITS = {
    'P': "Pressure [Pa]", 'T': "Temperature [K]", 'rho': "Density [kg/m³]", 'u': "Specific internal energy [J/kg]",
    's': "Specific entropy [J/(kg·K)]", 'cp': "Isobaric heat capacity [J/(kg·K)]", 'cv': "Isochoric heat capacity [J/(kg·K)]",
    'alpha': "Thermal expansion coefficient [K⁻¹]", 'nabla_ad': "Adiabatic gradient `(d ln T / d ln P)_S` [dimensionless]",
    'phase': "Phase identifier (see phase codes)", 'K_T': "Isothermal bulk modulus [Pa]", 'K_S': "Adiabatic bulk modulus [Pa]",
    'mu': "Unrelaxed (infinite-frequency) shear modulus [Pa]",
}


def material(name):
    """Melting curve, solid phase function, per-phase EoS, and table phase labels of one material."""
    if name == 'iron':
        from paleos import iron_eos as m
        labels = {'solid-alpha': 'solid-alpha-bcc', 'solid-delta': 'solid-delta-bcc', 'solid-gamma': 'solid-gamma-fcc',
                  'solid-epsilon': 'solid-epsilon-hcp', 'liquid': 'liquid'}
        return {'T_m': m.T_melt_Fe, 'solid_phase': m.get_iron_solid_phase, 'map': m.IronEoS()._phase_eos_map, 'labels': labels}
    from paleos import mgsio3_eos as m
    eos = m.MgSiO3EoS()._phase_eos_map
    return {'T_m': m.T_melt_MgSiO3, 'solid_phase': m.get_mgsio3_solid_phase, 'map': eos, 'labels': {k: k for k in eos}}


def log_axis(x_min, x_max, ppd):
    """Log-uniform axis of the full-phase tables, identical node values."""
    log_min, log_max = np.log10(x_min), np.log10(x_max)
    return 10 ** np.linspace(log_min, log_max, int(np.ceil((log_max - log_min) * ppd)) + 1)


def properties(eos, P, T):
    """The ten quantities at (P, T), NaN for any the EoS cannot return."""
    out = []
    for method in METHODS:
        try:
            out.append(float(getattr(eos, method)(P, T)))
        except Exception:
            out.append(np.nan)
    return out


def branch_eos(mat, branch, P, T):
    """(EoS, table label) of a branch at (P, T)."""
    api = 'liquid' if branch == 'liquid' else mat['solid_phase'](P, T)
    return mat['map'][api], mat['labels'][api]


def in_extent(branch, T, T_m):
    return T <= SOLID_MAX * T_m if branch == 'solid' else T >= LIQUID_MIN * T_m


_WORKER = {}


def _init_worker(name):
    _WORKER['mat'] = material(name)


def _isobar(args):
    """Rows of one isobar as (rows, nodes in the extent, omitted out of scope, omitted without a state)."""
    branch, P, T_axis = args
    mat = _WORKER['mat']
    T_m = mat['T_m'](P)
    rows, n_in, n_scope, n_fail = [], 0, 0, 0
    for T in T_axis:
        if not in_extent(branch, T, T_m):
            continue
        n_in += 1
        eos, label = branch_eos(mat, branch, P, T)
        # Liquid iron with gamma < 2/3 lies outside PALEOS scope, as in the full-phase table
        if label == 'liquid' and hasattr(eos, 'in_scope') and not eos.in_scope(P, T):
            n_scope += 1
            continue
        q = properties(eos, P, T)
        if not np.isfinite(q[:9]).all():
            n_fail += 1
            continue
        rows.append((P, T, *q, label))
    return rows, n_in, n_scope, n_fail


def short_e(x):
    """One significant digit with a bare exponent, as the full-phase headers write it (2e-6)."""
    mantissa, exponent = f"{x:.0e}".split('e')
    return f"{mantissa}e{int(exponent)}"


def fmt(x):
    return "NaN".rjust(16) if np.isnan(x) else f"{x:.8e}"


def format_row(r):
    P, T, rho, u, s, cp, cv, alpha, nabla_ad, K_T, K_S, mu, label = r
    return (f"{fmt(P)} {fmt(T)} {fmt(rho)} {fmt(u)} {fmt(s)} {fmt(cp)} {fmt(cv)} {fmt(alpha)} {fmt(nabla_ad)} "
            f"{label} {fmt(K_T)} {fmt(K_S)} {fmt(mu)}\n")


def to_columns(rows):
    cols = {k: np.array([r[i] for r in rows], dtype=float) for i, k in enumerate(('P', 'T') + QUANTITIES)}
    cols['phase'] = np.array([r[-1] for r in rows], dtype=str)
    return cols


def code_digest():
    """SHA-256 of the package sources and this script, so a resumed run refuses chunks from other code."""
    h = hashlib.sha256()
    for path in sorted(glob.glob(os.path.join(HERE, '..', 'paleos', '*.py'))) + [os.path.abspath(__file__)]:
        with open(path, 'rb') as f:
            h.update(f.read())
    return h.hexdigest()


def commit_id():
    return subprocess.run(['git', 'describe', '--always', '--dirty', '--abbrev=7'], cwd=HERE,
                          capture_output=True, text=True, check=True).stdout.strip()


def interpolation_error(name, branch, cols, P_axis, T_axis, n=4000, seed=1):
    """Median and 99th percentile of the relative density error of bilinear interpolation in (log10 P, log10 T), at random
    points inside complete cells, against the EoS of the branch."""
    from scipy.interpolate import RegularGridInterpolator
    lp, lt = np.log10(P_axis), np.log10(T_axis)
    i = np.rint((np.log10(cols['P']) - lp[0]) / (lp[1] - lp[0])).astype(int)
    j = np.rint((np.log10(cols['T']) - lt[0]) / (lt[1] - lt[0])).astype(int)
    grid = np.full((lp.size, lt.size), np.nan)
    grid[i, j] = cols['rho']
    interp = RegularGridInterpolator((lp, lt), grid)
    mat, rng, err = material(name), np.random.default_rng(seed), []
    while len(err) < n:
        q = np.column_stack([rng.uniform(lp[0], lp[-1], 4 * n), rng.uniform(lt[0], lt[-1], 4 * n)])
        r = interp(q)
        for (x, y), rho in zip(q[np.isfinite(r)], r[np.isfinite(r)]):
            eos, _ = branch_eos(mat, branch, 10 ** x, 10 ** y)
            exact = properties(eos, 10 ** x, 10 ** y)[0]
            if np.isfinite(exact):
                err.append(abs(rho / exact - 1))
            if len(err) == n:
                break
    return np.median(err), np.percentile(err, 99)


TITLE = {'iron': 'iron', 'mgsio3': 'MgSiO₃'}
SOLID_SOURCES = {
    'iron': [('α-Fe, δ-Fe, γ-Fe', "Dorogokupets et al. (2017)"),
             ('ε-Fe', "Miozzi et al. (2020) below 210 GPa, Hakim et al. (2018) above 410 GPa, blended in between"),
             ('Phase boundaries', "Dorogokupets et al. (2017)"),
             ('K_T, K_S', "EoS of each phase, with `K_S = K_T cp / cv`"),
             ('mu', "cold curve of Stixrude & Lithgow-Bertelloni (2024), softened toward melting after Nadal & Le Poac (2003) with constants fitted to Martorell et al. (2013)")],
    'mgsio3': [('En, LP-CEn, HP-CEn', "Sokolova et al. (2022)"), ('Bridgmanite', "Wolf et al. (2015)"),
               ('Post-perovskite', "Sakai et al. (2016)"),
               ('Phase boundaries', "Sokolova et al. (2022) among the pyroxenes, an empirical cutoff at 12 GPa from pyroxene to bridgmanite, Ono & Oganov (2005) from bridgmanite to post-perovskite"),
               ('K_T, K_S', "EoS of each phase, with `K_S = K_T cp / cv`"),
               ('mu', "Stixrude & Lithgow-Bertelloni (2005, 2024) at the PALEOS volume")],
}
LIQUID_SOURCES = {
    'iron': [('Liquid', "Luo et al. (2024)"), ('K_T, K_S', "EoS, with `K_S = K_T cp / cv`"),
             ('mu', "unrelaxed modulus fitted to Xian et al. (2019). The relaxed modulus of a liquid is zero.")],
    'mgsio3': [('Liquid', "Wolf & Bower (2018), with the parameters of Luo & Deng (2025)"), ('K_T, K_S', "RTpress"),
               ('mu', "unrelaxed modulus of MgSiO₃ glass at the same density (Ghosh et al. 2014), held at its 3.0 g/cm³ value below that density. The relaxed modulus of a liquid is zero.")],
}
IRON_DENSER = "On the melting curve liquid iron (Luo et al. 2024) is denser than the solid from 1 bar to the 98.5 GPa triple point, by 7.4% at 1 bar and 2.5% at 80 GPa."
CALIBRATED = {'iron': "The melting curve of Anzellini et al. (2013) rests on experiments up to 200 GPa and is extrapolated above.",
              'mgsio3': "The melting curve of Fei et al. (2021) rests on shock experiments up to 1254 GPa and is extrapolated above."}
MELTING_LIMITS = {
    'iron': ["The melting curve is not the crossing of the Gibbs energies of the two EoS. The latent heat `(u_liquid - u_solid) + P (1/rho_liquid - 1/rho_solid)` differs from `T_m (s_liquid - s_solid)` by a factor of 2.4 to 3.0 below 10 GPa, 1.0 to 2.4 up to 98.5 GPa, 0.8 to 1.1 up to 1 TPa, and up to 4.6 above.",
             IRON_DENSER + " The Clausius-Clapeyron slope of the two EoS therefore has the opposite sign to the curve there. Above, it is 0.75 to 2.6 times the slope of the curve up to 1 TPa and 0.1 to 0.7 times beyond."],
    'mgsio3': ["The melting curve is not the crossing of the Gibbs energies of the two EoS. The latent heat `(u_liquid - u_solid) + P (1/rho_liquid - 1/rho_solid)` differs from `T_m (s_liquid - s_solid)` by a factor of 0.7 to 1.3 up to 1 TPa, falls through zero at 4.2 TPa, and reaches -36 at 100 TPa.",
               "Above 0.79 TPa the liquid is denser than post-perovskite on the curve, and the Clausius-Clapeyron slope of the two EoS has the opposite sign to the curve."],
}
MELTING = {'iron': "Anzellini et al. (2013)", 'mgsio3': "Belonoshko et al. (2005) below 2.55 GPa, Fei et al. (2021) above"}
PHASE_CODES = {
    'iron': [('solid-alpha-bcc', "α-Fe (bcc), low T, low P"), ('solid-delta-bcc', "δ-Fe (bcc), high T, low P"),
             ('solid-gamma-fcc', "γ-Fe (fcc), intermediate conditions"), ('solid-epsilon-hcp', "ε-Fe (hcp), high P")],
    'mgsio3': [('solid-en', "orthoenstatite (Pbca), high T or low P"), ('solid-lpcen', "low-pressure clinoenstatite (P2₁/c), low T"),
               ('solid-hpcen', "high-pressure clinoenstatite (C2/c), moderate to high P"), ('solid-brg', "bridgmanite (Pbnm), high P"),
               ('solid-ppv', "post-perovskite (Cmcm), very high P")],
}


def table_header(args, n_P, n_T, n_in, n_written, n_scope, n_fail, err, commit):
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    mat, solid = args.material, args.kind == 'solid'
    full = f"paleos_{mat}_eos_table_pt{'_highres' if args.ppd == 600 else ''}.dat"
    top = [('Release', args.release), ('Release DOI', args.release_doi),
           ('Reference', "Attia et al. (2026), A&A 713, A225"), ('Article DOI', "10.1051/0004-6361/202660790"),
           ('Code', f"https://github.com/maraattia/PALEOS, commit {commit}")]
    if solid:
        what = f"solid {TITLE[mat]}, continued above its melting curve in the phase stable just below T_m(P)"
        extent = f"from {T_MIN:g} K to `{SOLID_MAX:g} T_m(P)`"
        codes = PHASE_CODES[mat]
        sources = SOLID_SOURCES[mat] + [('Melting curve', MELTING[mat])]
    else:
        what = f"liquid {TITLE[mat]}, continued below its melting curve"
        extent = f"from `{LIQUID_MIN:g} T_m(P)` to {T_MAX:.0e} K"
        codes = [('liquid', f"liquid {TITLE[mat]}")]
        sources = LIQUID_SOURCES[mat] + [('Melting curve', MELTING[mat])]
    omitted = []
    if n_scope:
        omitted.append(f"{n_scope:,} out of PALEOS scope")
    if n_fail:
        omitted.append(f"{n_fail:,} without an EoS state")
    notes = [('-', "Interpolate bilinearly in `(log10 P, log10 T)`. The nodes are those of the full-phase table, and where this branch is the stable phase its rows equal the rows of `" + full + "`.")]
    if n_scope:
        notes.append(('-', "Liquid iron where the Grüneisen parameter of Luo et al. (2024) falls below 2/3, the monatomic ideal-gas value, is outside PALEOS scope and omitted, as in the full-phase table."))
    if n_fail:
        notes.append(('-', "Nodes where the EoS has no solution are omitted, as in the full-phase table."))
    if np.isfinite(err[0]):
        notes.append(('-', f"Bilinear interpolation of the density differs from the EoS by a median relative error of {short_e(err[0])} and a 99th percentile of {short_e(err[1])}, measured at 4000 random points inside complete cells."))
    usage = [('code', line) for line in [
        "import numpy as np",
        "from scipy.interpolate import RegularGridInterpolator",
        "",
        "cols = ['P', 'T', 'rho', 'u', 's', 'cp', 'cv', 'alpha', 'nabla_ad',",
        "        'phase', 'K_T', 'K_S', 'mu']",
        f"path = '{os.path.basename(args.output)}'",
        "data = np.genfromtxt(path, names=cols, dtype=None, encoding='utf-8')",
        "",
        "# Rebuild the full regular grid, with NaN where no row",
        f"n_P, n_T = {n_P}, {n_T}",
        f"log_P = np.linspace(np.log10({P_MIN:.8e}),",
        f"                    np.log10({P_MAX:.8e}), n_P)",
        f"log_T = np.linspace(np.log10({T_MIN:.8e}),",
        f"                    np.log10({T_MAX:.8e}), n_T)",
        "i = np.rint((np.log10(data['P']) - log_P[0]) / (log_P[1] - log_P[0]))",
        "j = np.rint((np.log10(data['T']) - log_T[0]) / (log_T[1] - log_T[0]))",
        "rho = np.full((n_P, n_T), np.nan)",
        "rho[i.astype(int), j.astype(int)] = data['rho']",
        "",
        "interp_rho = RegularGridInterpolator((log_P, log_T), rho)",
        "P_q, T_q = 100e9, 4000  # 100 GPa, 4000 K",
        "rho_q = interp_rho([[np.log10(P_q), np.log10(T_q)]])[0]",
    ]]
    return format_header(f"PALEOS {args.kind} {TITLE[mat]} equation of state lookup table", top, [
        ('Description', [f"Precomputed thermodynamic properties and elastic moduli of {what}, for the {args.kind} side of partial-melting models. A separate table holds the other side."]),
        ('Generation', [
            ('Generated', timestamp),
            ('Resolution', f"{args.ppd} points per decade, log-uniform in P and T"),
            ('Grid size', f"{n_P} x {n_T} = {n_P * n_T:,} points, `{n_in:,} in the extent` `({n_written:,} written" + (', ' + ', '.join(omitted) if omitted else '') + ")`"),
        ]),
        ('Domain', [
            ('Pressure', f"[{P_MIN:.8e}, {P_MAX:.8e}] Pa"),
            ('Temperature', f"[{T_MIN:.8e}, {T_MAX:.8e}] K"),
            ('Extent', f"{extent} on each isobar, with T_m the melting curve under sources. Nodes outside it have no row."),
        ]),
        ('Columns', [(f"{i:>2}  {c}", UNITS[c]) for i, c in enumerate(COLUMNS, start=1)]),
        ('Phase codes', codes),
        ('Sources', sources),
        ('Interpolation notes', notes),
        ('Known limits', [
            ('-', ("Above T_m(P) the solid is superheated, a metastable state that the EoS of each phase continues without calibration there." if solid
                   else "Below T_m(P) the liquid is supercooled, a metastable state that the liquid EoS continues without calibration there.")),
            *([('-', "The entropy of the supercooled liquid falls below that of the solid at the same P and T below `0.75 T_m` at 1 bar, `0.59 T_m` at 5 GPa, and `0.52 T_m` at 10 GPa, and again above about 10 TPa, up to `0.63 T_m` at 100 TPa. Between 12 GPa and 10 TPa it stays above the solid entropy down to `0.5 T_m`.")] if (mat, args.kind) == ('mgsio3', 'liquid') else []),
            *([('-', "In the superheated hcp solid between 210 and 410 GPa, where the hcp properties blend Miozzi et al. (2020) and Hakim et al. (2018), s rises with P along isotherms, against the Maxwell relation `(ds/dP)_T = -alpha/rho`. This starts at T_m near 280 GPa and spans about 232 to 356 GPa at `1.2 T_m`.")] if (mat, args.kind) == ('iron', 'solid') else []),
            *([('-', IRON_DENSER)] if mat == 'iron' else []),
            ('-', CALIBRATED[mat]),
            ('-', f"Every limit listed in the header of `{full}` applies to the states this table shares with it."),
        ]),
        ('Usage example (Python)', usage),
    ])


def superheated_blend(cols):
    """Superheated hcp rows inside the Miozzi et al. (2020) to Hakim et al. (2018) blend window, where s rises with P along
    isotherms (a known limit of the blend, stated in the header)."""
    from paleos.iron_eos import HcpIronEos, T_melt_Fe
    hcp = HcpIronEos()
    P, T = cols['P'], cols['T']
    in_window = (cols['phase'] == 'solid-epsilon-hcp') & (hcp.P_low <= P) & (P <= hcp.P_high)
    return in_window & (T > np.vectorize(T_melt_Fe)(P))


def run_table(args):
    P_axis, T_axis = log_axis(P_MIN, P_MAX, args.ppd), log_axis(T_MIN, T_MAX, args.ppd)
    if args.pressures:
        # Each requested pressure with its two neighbors, so the checks along isotherms have their stencils
        centers = {int(np.argmin(abs(np.log10(P_axis) - np.log10(p)))) for p in args.pressures}
        rows = sorted({i for c in centers for i in (c - 1, c, c + 1) if 0 <= i < P_axis.size})
        # Overlapping triplets merge into one run of consecutive isobars, checked as a whole
        blocks = [[rows[0]]]
        for i in rows[1:]:
            blocks[-1].append(i) if i == blocks[-1][-1] + 1 else blocks.append([i])
    else:
        blocks = [list(range(P_axis.size))]
    idx = [i for b in blocks for i in b]
    commit = commit_id()
    parts = args.output + '.parts'
    meta = {'material': args.material, 'kind': args.kind, 'ppd': args.ppd, 'rows': idx, 'commit': commit,
            'code': code_digest(), 'chunk': CHUNK}
    if os.path.isdir(parts):
        with open(os.path.join(parts, 'meta.json')) as f:
            if json.load(f) != meta:
                raise SystemExit(f"{parts} holds a run with other settings or code. Delete it to start over.")
    else:
        os.makedirs(parts)
        with open(os.path.join(parts, 'meta.json'), 'w') as f:
            json.dump(meta, f)
    chunks = [idx[i:i + CHUNK] for i in range(0, len(idx), CHUNK)]
    path = lambda c, ext: os.path.join(parts, f"chunk_{c:05d}.{ext}")
    pending = [c for c in range(len(chunks)) if not os.path.isfile(path(c, 'npz'))]
    print(f"{args.material} {args.kind}, {args.ppd} ppd: {len(idx)} isobars, {len(chunks) - len(pending)} of {len(chunks)} chunks done", flush=True)

    tasks = ((args.kind, P_axis[i], T_axis) for c in pending for i in chunks[c])
    if args.processes == 1:
        _init_worker(args.material)
        results = map(_isobar, tasks)
    else:
        import multiprocessing as mp
        pool = mp.get_context('fork').Pool(args.processes, initializer=_init_worker, initargs=(args.material,))
        results = pool.imap(_isobar, tasks, chunksize=1)
    for c in pending:
        rows, counts = [], np.zeros(3, dtype=int)
        for _ in chunks[c]:
            r, *n = next(results)
            rows += r
            counts += n
        with open(path(c, 'tmp.txt'), 'w') as f:
            f.writelines(format_row(r) for r in rows)
        np.savez(path(c, 'tmp.npz'), counts=counts, **to_columns(rows))
        os.replace(path(c, 'tmp.txt'), path(c, 'txt'))
        os.replace(path(c, 'tmp.npz'), path(c, 'npz'))
        print(f"  chunk {c + 1}/{len(chunks)} saved", flush=True)
    if args.processes != 1:
        pool.close()

    parts_cols, counts = [], np.zeros(3, dtype=int)
    for c in range(len(chunks)):
        with np.load(path(c, 'npz')) as z:
            parts_cols.append({k: z[k] for k in z.files if k != 'counts'})
            counts += z['counts']
    cols = {k: np.concatenate([p[k] for p in parts_cols]) for k in parts_cols[0]}
    del parts_cols
    label = os.path.basename(args.output)
    exempt = superheated_blend if (args.material, args.kind) == ('iron', 'solid') else None
    if len(blocks) == 1:
        check_table_consistency(cols, label, exempt=exempt)
    for b in blocks if len(blocks) > 1 else []:
        sel = np.isin(cols['P'], P_axis[b])
        check_table_consistency({k: v[sel] for k, v in cols.items()}, f"{label} near {P_axis[b[len(b) // 2]]:.3e} Pa", exempt=exempt)
    n_in, n_scope, n_fail = (int(x) for x in counts)
    n_written = cols['P'].size
    err = interpolation_error(args.material, args.kind, cols, P_axis, T_axis) if len(blocks) == 1 else (np.nan, np.nan)
    print(f"{n_in:,} nodes in the extent, {n_written:,} written, {n_scope:,} out of scope, {n_fail:,} without a state; "
          f"density interpolation error median {err[0]:.1e}, p99 {err[1]:.1e}", flush=True)
    with open(args.output + '.tmp', 'w') as f:
        f.write(table_header(args, P_axis.size, T_axis.size, n_in, n_written, n_scope, n_fail, err, commit))
        f.write('# ' + ' '.join(COLUMNS) + '\n')
        for c in range(len(chunks)):
            with open(path(c, 'txt')) as b:
                shutil.copyfileobj(b, f, 1 << 24)
    os.replace(args.output + '.tmp', args.output)
    shutil.rmtree(parts)
    print(f"Wrote {args.output} ({os.path.getsize(args.output) / 1e6:.1f} MB)")


def run_melting(args):
    """Melting curve on the pressure nodes where T_m lies within the tables, with the state of each branch at T_m."""
    mat = material(args.material)
    P_axis = log_axis(P_MIN, P_MAX, args.ppd)
    rows = []
    for P in P_axis:
        T_m = mat['T_m'](P)
        if T_m > T_MAX:
            break
        solid, s_label = branch_eos(mat, 'solid', P, T_m)
        liquid, _ = branch_eos(mat, 'liquid', P, T_m)
        qs, ql = properties(solid, P, T_m), properties(liquid, P, T_m)
        if not np.isfinite(qs[:3] + ql[:3]).all():
            raise RuntimeError(f"no state of both branches at T_m = {T_m:.2f} K, P = {P:.6e} Pa")
        rows.append((P, T_m, qs[2], ql[2], qs[0], ql[0], qs[1], ql[1], s_label))
    cols = ['P', 'T_m', 's_solid', 's_liquid', 'rho_solid', 'rho_liquid', 'u_solid', 'u_liquid', 'phase_solid']
    units = {'P': "Pressure [Pa]", 'T_m': "Melting temperature [K]",
             's_solid': "Specific entropy of the solid at T_m [J/(kg·K)]", 's_liquid': "Specific entropy of the liquid at T_m [J/(kg·K)]",
             'rho_solid': "Density of the solid at T_m [kg/m³]", 'rho_liquid': "Density of the liquid at T_m [kg/m³]",
             'u_solid': "Specific internal energy of the solid at T_m [J/kg]", 'u_liquid': "Specific internal energy of the liquid at T_m [J/kg]",
             'phase_solid': "Phase of the solid at T_m (see the solid table)"}
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    head = format_header(f"PALEOS {TITLE[args.material]} melting curve", [
        ('Release', args.release), ('Release DOI', args.release_doi),
        ('Reference', "Attia et al. (2026), A&A 713, A225"), ('Article DOI', "10.1051/0004-6361/202660790"),
        ('Code', f"https://github.com/maraattia/PALEOS, commit {commit_id()}")], [
        ('Description', [f"Melting curve of {TITLE[args.material]} with the state of the solid and the liquid on it, the edges of the solid and liquid tables of the same release. The curve is a fit from the literature, and the entropies and densities come from the EoS of each phase."]),
        ('Generation', [('Generated', timestamp),
                        ('Pressure', f"{args.ppd} points per decade from {P_MIN:.0e} Pa, the pressure nodes of the tables, up to the last node where T_m does not exceed {T_MAX:.0e} K ({len(rows)} rows)")]),
        ('Columns', [(f"{i:>2}  {c}", units[c]) for i, c in enumerate(cols, start=1)]),
        ('Sources', [('Melting curve', MELTING[args.material]), ('EoS', "as in the headers of the solid and liquid tables")]),
        ('Known limits', [('-', t) for t in MELTING_LIMITS[args.material] + [CALIBRATED[args.material],
                          "Every limit listed in the headers of the solid and liquid tables applies to the states of this file."]]),
    ])
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w') as f:
        f.write(head)
        f.write('# ' + ' '.join(cols) + '\n')
        for r in rows:
            f.write(' '.join(fmt(x) for x in r[:-1]) + f" {r[-1]}\n")
    print(f"Wrote {args.output} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('material', choices=['iron', 'mgsio3'])
    ap.add_argument('kind', choices=['solid', 'liquid', 'melting'])
    ap.add_argument('--ppd', type=int, choices=[150, 600], help="150 by default, 600 for the melting curve")
    ap.add_argument('--processes', type=int, default=os.cpu_count())
    ap.add_argument('--pressures', type=lambda s: [float(x) for x in s.split(',')],
                    help="comma-separated pressures [Pa]: generate only the isobars nearest to them, each with its two neighbors")
    ap.add_argument('--output')
    ap.add_argument('--release', default=RELEASE)
    ap.add_argument('--release-doi', default=RELEASE_DOI)
    args = ap.parse_args()
    args.ppd = args.ppd or (600 if args.kind == 'melting' else 150)
    if args.kind == 'melting':
        args.output = args.output or os.path.join(HERE, 'solid_liquid', f"paleos_{args.material}_melting_curve.dat")
        run_melting(args)
    else:
        suffix = '_highres' if args.ppd == 600 else ''
        args.output = args.output or os.path.join(HERE, 'solid_liquid', f"paleos_{args.material}_tables_pt_proteus_{args.kind}{suffix}.dat")
        run_table(args)


if __name__ == '__main__':
    main()
