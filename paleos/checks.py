"""
Thermodynamic consistency checks for tabulated EoS rows, shared by every PALEOS table generator.

Each row is a dict with keys P [Pa], T [K], rho, u, s, cp, cv, alpha, nabla_ad (SI, per kg), and phase. The rules hold for any material and any table:

- finite: every quantity is finite.
- heat_capacities: C_V > 0 and C_P >= C_V (equivalent to K_T > 0).
- nabla_ad: nabla_ad = P alpha / (rho C_P), to 1e-6.
- entropy_isobar: s rises with T along every isobar, phase boundaries included.
- density_isotherm: rho rises with P along every isotherm within one phase.
- entropy_isotherm: s falls with P along every isotherm within one phase where alpha > 0, as the Maxwell relation (ds/dP)_T = -alpha/rho requires.
- alpha, cp, first_law: within one phase, by centered differences along each isobar, alpha matches -d ln(rho)/dT, C_P matches T ds/dT, and du matches T ds - P dv, each to rel_tol plus half the change of the tabulated quantity across the three-point stencil, which bounds the truncation error of the difference where the quantity varies fast (near a spinodal, for instance).

Rows that carry the elastic moduli K_T, K_S, and mu (Pa) also face these rules:

- finite: K_T and K_S are finite. mu may be NaN, where no shear model applies or the model is out of range.
- bulk_moduli: K_T > 0 and K_S / K_T = C_P / C_V, to 1e-6.
- shear_modulus: mu > 0 wherever it is not NaN.
- K_T: within one phase, by centered differences along each isotherm, K_T matches d P / d ln(rho), to the same tolerance as alpha.
"""

import numpy as np

QUANTITIES = ('rho', 'u', 's', 'cp', 'cv', 'alpha', 'nabla_ad')
MODULI = ('K_T', 'K_S', 'mu')


def as_columns(rows):
    """The rows as a dict of arrays, one per key. Accepts a list of row dicts or such a dict already, which saves memory for large tables."""
    if isinstance(rows, dict):
        return rows
    if not rows:
        return {}
    return {k: np.array([r[k] for r in rows], dtype=object if k in ('phase', 'kind') else None) for k in rows[0]}


def _select(cols, mask):
    return {k: v[mask] for k, v in cols.items()}


def table_consistency_problems(rows, rel_tol=0.1, exempt=None):
    """Return the list of failure messages, one per broken rule, empty if the rows pass. rows is a list of row dicts or a dict of column arrays. exempt, a function of the columns returning a boolean array, takes rows out of the entropy_isotherm rule, for a documented limit of the EoS where s and alpha disagree in sign. A step that touches an exempt row is skipped."""
    cols = as_columns(rows)
    if not cols:
        return []
    P = np.asarray(cols['P'], dtype=float)
    T = np.asarray(cols['T'], dtype=float)
    moduli = 'K_T' in cols
    q = {k: np.asarray(cols[k], dtype=float) for k in QUANTITIES + (MODULI if moduli else ())}
    phase = np.asarray(cols['phase'])
    exempt_rows = np.zeros(P.size, bool) if exempt is None else np.asarray(exempt(cols), bool)
    problems = []

    def report(rule, bad, what, idx):
        if bad.any():
            k = idx[np.flatnonzero(bad)[0]]
            problems.append(f"[{rule}] {bad.sum()} rows with {what} (first at P = {P[k]:.6e} Pa, T = {T[k]:.2f} K, {phase[k]})")

    all_rows = np.arange(P.size)
    finite = np.isfinite(np.column_stack([q[k] for k in QUANTITIES + (('K_T', 'K_S') if moduli else ())])).all(axis=1)
    report('finite', ~finite, "NaN or infinite values", all_rows)

    with np.errstate(invalid='ignore', divide='ignore'):
        bad = finite & (~(q['cv'] > 0) | ~(q['cp'] >= q['cv']))
        report('heat_capacities', bad, "C_V <= 0 or C_P < C_V", all_rows)

        lhs, rhs = q['nabla_ad'] * q['rho'] * q['cp'], P * q['alpha']
        bad = finite & ~(np.abs(lhs - rhs) <= 1e-6 * np.abs(rhs))
        report('nabla_ad', bad, "nabla_ad != P alpha / (rho C_P)", all_rows)

        if moduli:
            bad = finite & (~(q['K_T'] > 0) | ~(np.abs(q['K_S'] * q['cv'] - q['K_T'] * q['cp']) <= 1e-6 * np.abs(q['K_T'] * q['cp'])))
            report('bulk_moduli', bad, "K_T <= 0 or K_S / K_T != C_P / C_V", all_rows)
            bad = ~np.isnan(q['mu']) & ~(q['mu'] > 0)
            report('shear_modulus', bad, "mu <= 0", all_rows)

        # Along isobars, in order of rising T
        o = np.lexsort((T, P))
        Po, To, ph, fo = P[o], T[o], phase[o], finite[o]
        rho, s, u, cp, alpha = (q[k][o] for k in ('rho', 's', 'u', 'cp', 'alpha'))
        step = (Po[1:] == Po[:-1]) & fo[1:] & fo[:-1]
        bad = step & ~(np.diff(s) > 0)
        report('entropy_isobar', bad, "entropy not rising with T along the isobar", o)

        # Centered differences on interior rows whose two neighbors share the isobar and the phase
        inner = (Po[2:] == Po[:-2]) & (ph[2:] == ph[1:-1]) & (ph[:-2] == ph[1:-1]) & fo[2:] & fo[1:-1] & fo[:-2]
        Tc, Pc = To[1:-1], Po[1:-1]
        dlnT = np.log(To[2:] / To[:-2])
        ds, du, dv = s[2:] - s[:-2], u[2:] - u[:-2], 1 / rho[2:] - 1 / rho[:-2]
        pad = lambda m: np.concatenate([[False], m, [False]])
        alpha_fd = -np.log(rho[2:] / rho[:-2]) / (Tc * dlnT)
        bad = inner & ~(np.abs(alpha[1:-1] - alpha_fd) <= rel_tol * np.abs(alpha_fd) + 0.5 * np.abs(alpha[2:] - alpha[:-2]))
        report('alpha', pad(bad), f"alpha off -d ln(rho)/dT by more than {rel_tol:.0%}", o)
        cp_fd = ds / dlnT
        bad = inner & ~(np.abs(cp[1:-1] - cp_fd) <= rel_tol * np.abs(cp_fd) + 0.5 * np.abs(cp[2:] - cp[:-2]))
        report('cp', pad(bad), f"C_P off T ds/dT by more than {rel_tol:.0%}", o)
        work = Tc * ds - Pc * dv
        slack = 0.5 * np.abs((To[2:] - To[:-2]) * ds)
        bad = inner & ~(np.abs(du - work) <= rel_tol * (np.abs(Tc * ds) + np.abs(Pc * dv)) + slack)
        report('first_law', pad(bad), f"du off T ds - P dv by more than {rel_tol:.0%}", o)

        # Along isotherms, in order of rising P, within one phase
        o = np.lexsort((P, T))
        step = (T[o][1:] == T[o][:-1]) & (phase[o][1:] == phase[o][:-1]) & finite[o][1:] & finite[o][:-1]
        bad = step & ~(np.diff(q['rho'][o]) > 0)
        report('density_isotherm', bad, "density not rising with P along the isotherm", o)
        expands = (q['alpha'][o][1:] > 0) & (q['alpha'][o][:-1] > 0)
        kept = ~exempt_rows[o][1:] & ~exempt_rows[o][:-1]
        bad = step & expands & kept & ~(np.diff(q['s'][o]) < 0)
        report('entropy_isotherm', bad, "entropy not falling with P along the isotherm where alpha > 0", o)

        if moduli:
            To, ph, fo, K, rho = T[o], phase[o], finite[o], q['K_T'][o], q['rho'][o]
            inner = (To[2:] == To[:-2]) & (ph[2:] == ph[1:-1]) & (ph[:-2] == ph[1:-1]) & fo[2:] & fo[1:-1] & fo[:-2]
            K_fd = (P[o][2:] - P[o][:-2]) / np.log(rho[2:] / rho[:-2])
            bad = inner & ~(np.abs(K[1:-1] - K_fd) <= rel_tol * np.abs(K_fd) + 0.5 * np.abs(K[2:] - K[:-2]))
            report('K_T', pad(bad), f"K_T off dP/d ln(rho) by more than {rel_tol:.0%}", o)

    return problems


def check_table_consistency(rows, label, rel_tol=0.1, strict=True, exempt=None):
    """Raise ValueError if the rows of a table break any rule, otherwise print a one-line pass report. With strict=False the failures are printed and the table can still be written, for a table with known open defects. exempt is passed to table_consistency_problems."""
    problems = table_consistency_problems(rows, rel_tol=rel_tol, exempt=exempt)
    n = len(rows['P']) if isinstance(rows, dict) else len(rows)
    if problems:
        message = f"{label} fails the thermodynamic consistency check:\n  " + "\n  ".join(problems)
        if strict:
            raise ValueError(message)
        print("WARNING, written anyway (strict=False): " + message)
        return
    print(f"{label}: all {n:,} rows pass the consistency check.")


def ps_table_problems(rows, rel_tol=0.1, exempt=None, allow_multivalued=None):
    """Failure messages of a pressure-entropy table (paleos.pressure_entropy), empty if the rows pass.

    Rows carry P, s, T, the tabulated quantities, phase, x, the node index k of s, the entropy s_eos of the EoS at (P, T), and kind ('phase', 'band', 'multivalued', or 'failed'). The single-phase rows go through table_consistency_problems, whose rules along isobars apply (finite values, heat capacities, nabla_ad, moduli, entropy rising with T, and alpha, C_P, and the first law by differences). Its rules along isotherms find no pairs, since inverted temperatures do not repeat across pressures, and the isentrope rules below stand in for them. The table as a whole faces these:

    - converged: no node where the inversion failed.
    - multivalued: no node whose entropy the isobar reaches more than once.
    - round_trip: s_eos = s to 1e-8 of |s| + C_P (the zero of s is a reference-state convention).
    - temperature_isobar: T rises with s along every isobar within one phase and stays at T_tr within one coexistence band, with 0 < x < 1 there.
    - band: every band row has finite T, rho, u, nabla_ad, and x, and within one band along an isobar 1/rho, u, and x are linear in s (the lever rule).
    - cp: within one phase along each isobar, C_P matches T ds/dT by centered differences.
    - nabla_ad, K_S: along each isentrope (one s node), within one phase or one band, nabla_ad matches d ln T / d ln P, and K_S matches dP / d ln(rho) in one phase, by centered differences over three consecutive pressure rows.

    rows is a list of row dicts or a dict of column arrays. exempt, a function of the columns returning a boolean array, takes rows out of the two isentrope rules, for a documented limit of the EoS where s and nabla_ad disagree. A stencil that touches an exempt row is skipped. allow_multivalued, of the same form, marks where a multivalued node is a documented limit of the phase diagram.
    """
    cols = as_columns(rows)
    if not cols:
        return []
    kind = np.asarray(cols['kind'])
    P = np.asarray(cols['P'], dtype=float)
    S = np.asarray(cols['s'], dtype=float)
    T = np.asarray(cols['T'], dtype=float)
    k = np.asarray(cols['k'])
    phase = np.asarray(cols['phase'])
    q = {n: np.asarray(cols[n], dtype=float) for n in ('rho', 'cp', 'nabla_ad', 'K_S', 'x', 's_eos')}
    problems = []

    def report(rule, bad, what, idx):
        if bad.any():
            j = idx[np.flatnonzero(bad)[0]]
            problems.append(f"[{rule}] {bad.sum()} rows with {what} (first at P = {P[j]:.6e} Pa, s = {S[j]:.6e} J/(kg K), {phase[j]})")

    all_rows = np.arange(P.size)
    report('converged', kind == 'failed', "no converged temperature", all_rows)
    allowed = np.asarray(allow_multivalued(cols), dtype=bool) if allow_multivalued is not None else np.zeros(P.size, bool)
    report('multivalued', (kind == 'multivalued') & ~allowed, "an entropy the isobar reaches more than once", all_rows)
    single = kind == 'phase'
    band = kind == 'band'
    with np.errstate(invalid='ignore', divide='ignore'):
        bad = single & ~(np.abs(q['s_eos'] - S) <= 1e-8 * (np.abs(S) + np.abs(q['cp'])))
        report('round_trip', bad, "s(P, T) of the EoS off the tabulated s", all_rows)
        bad = band & ~((q['x'] > 0) & (q['x'] < 1))
        report('temperature_isobar', bad, "a band fraction x outside (0, 1)", all_rows)
        u_col = np.asarray(cols['u'], dtype=float)
        bad = band & ~np.isfinite(np.column_stack([T, q['rho'], u_col, q['nabla_ad'], q['x']])).all(axis=1)
        report('band', bad, "a band row with a value that is not finite", all_rows)
        # Lever rule: within one band along an isobar, 1/rho, u, and x change with s at one constant rate
        o = np.lexsort((S, P))
        Po, So, ph, bo = P[o], S[o], phase[o], band[o]
        trio = (Po[2:] == Po[:-2]) & (ph[2:] == ph[1:-1]) & (ph[:-2] == ph[1:-1]) & bo[1:-1]
        lever_bad = np.zeros(trio.size, bool)
        for col in (1 / q['rho'], u_col, q['x']):
            c = col[o]
            r1 = (c[1:-1] - c[:-2]) / (So[1:-1] - So[:-2])
            r2 = (c[2:] - c[1:-1]) / (So[2:] - So[1:-1])
            lever_bad |= trio & ~(np.abs(r2 - r1) <= 1e-6 * np.maximum(np.abs(r1), np.abs(r2)) + 1e-300)
        report('band', np.concatenate([[False], lever_bad, [False]]), "1/rho, u, or x not linear in s within a band", o)

        # Along isobars, in order of rising s
        o = np.lexsort((S, P))
        Po, To, ph, ko = P[o], T[o], phase[o], kind[o]
        same = (Po[1:] == Po[:-1]) & (ph[1:] == ph[:-1])
        bad = same & (ko[1:] == 'phase') & ~(np.diff(To) > 0)
        report('temperature_isobar', bad, "T not rising with s within one phase", o)
        bad = same & (ko[1:] == 'band') & ~(np.diff(To) == 0)
        report('temperature_isobar', bad, "T changing within one coexistence band", o)
        bad = (Po[1:] == Po[:-1]) & np.isfinite(To[1:]) & np.isfinite(To[:-1]) & ~(np.diff(To) >= 0)
        report('temperature_isobar', bad, "T falling with s", o)
        inner = (Po[2:] == Po[:-2]) & (ph[2:] == ph[1:-1]) & (ph[:-2] == ph[1:-1]) & (ko[1:-1] == 'phase')
        So, cp = S[o], q['cp'][o]
        cp_fd = To[1:-1] * (So[2:] - So[:-2]) / (To[2:] - To[:-2])
        bad = inner & ~(np.abs(cp[1:-1] - cp_fd) <= rel_tol * np.abs(cp_fd) + 0.5 * np.abs(cp[2:] - cp[:-2]))
        report('cp', np.concatenate([[False], bad, [False]]), f"C_P off T ds/dT by more than {rel_tol:.0%}", o)

        # Along isentropes, over consecutive pressure rows
        P_rows = np.unique(P)
        ip = np.searchsorted(P_rows, P)
        o = np.lexsort((ip, k))
        ipo, ko_, ph, kd = ip[o], k[o], phase[o], kind[o]
        lnP, lnT, nad, rho, KS = np.log(P[o]), np.log(T[o]), q['nabla_ad'][o], q['rho'][o], q['K_S'][o]
        # Stencils need equal pressure steps, so a table with missing pressure rows is never differenced across the gap
        even = np.abs((lnP[2:] - lnP[1:-1]) - (lnP[1:-1] - lnP[:-2])) <= 1e-6 * np.abs(lnP[2:] - lnP[:-2])
        free = ~np.asarray(exempt(cols), dtype=bool)[o] if exempt is not None else np.ones(o.size, bool)
        inner = (ko_[2:] == ko_[:-2]) & (ipo[2:] - ipo[:-2] == 2) & even & (ph[2:] == ph[1:-1]) & (ph[:-2] == ph[1:-1]) & (kd[1:-1] != 'multivalued') & free[2:] & free[1:-1] & free[:-2]
        nad_fd = (lnT[2:] - lnT[:-2]) / (lnP[2:] - lnP[:-2])
        bad = inner & ~(np.abs(nad[1:-1] - nad_fd) <= rel_tol * np.abs(nad_fd) + 0.5 * np.abs(nad[2:] - nad[:-2]))
        report('nabla_ad', np.concatenate([[False], bad, [False]]), f"nabla_ad off d ln T / d ln P along the isentrope by more than {rel_tol:.0%}", o)
        KS_fd = (P[o][2:] - P[o][:-2]) / np.log(rho[2:] / rho[:-2])
        bad = inner & (kd[1:-1] == 'phase') & ~(np.abs(KS[1:-1] - KS_fd) <= rel_tol * np.abs(KS_fd) + 0.5 * np.abs(KS[2:] - KS[:-2]))
        report('K_S', np.concatenate([[False], bad, [False]]), f"K_S off dP / d ln(rho) along the isentrope by more than {rel_tol:.0%}", o)

    if single.any():
        problems += table_consistency_problems(_select(cols, single), rel_tol=rel_tol)
    return problems


def check_ps_table(rows, label, rel_tol=0.1, strict=True, exempt=None, allow_multivalued=None):
    """Raise ValueError if a pressure-entropy table breaks any rule of ps_table_problems, otherwise print a one-line pass report. With strict=False the failures are printed and the table can still be written."""
    problems = ps_table_problems(rows, rel_tol=rel_tol, exempt=exempt, allow_multivalued=allow_multivalued)
    n = len(rows['P']) if isinstance(rows, dict) else len(rows)
    if problems:
        message = f"{label} fails the pressure-entropy consistency check:\n  " + "\n  ".join(problems)
        if strict:
            raise ValueError(message)
        print("WARNING, written anyway (strict=False): " + message)
        return
    print(f"{label}: all {n:,} rows pass the pressure-entropy consistency check.")
