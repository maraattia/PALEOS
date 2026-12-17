<p align="center">
  <img src="assets/paleos_logo.png" alt="PALEOS logo" width="200">
</p>

# PALEOS

Planetary Assemblage Layers: Equations Of State

PALEOS is an open-source Python package that computes the thermodynamic properties of planetary materials at the pressures and temperatures of planetary interiors.

If you use PALEOS or its tables, please cite: Attia, M., Lichtenberg, T., Jungová, E., & Sastre, M. 2026, "PALEOS: Multiphase equations of state and mass–radius relations for exoplanet interiors", A&A, 713, A225, [doi:10.1051/0004-6361/202660790](https://doi.org/10.1051/0004-6361/202660790) ([ADS](https://ui.adsabs.harvard.edu/abs/2026A%26A...713A.225A/abstract)).

> Just want the data? Precomputed tables are available on Zenodo, with no installation required:
>
> | EoS lookup tables (Fe, MgSiO₃, H₂O) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19000315.svg)](https://doi.org/10.5281/zenodo.19000315) |
> |---|---|
> | Mass–radius tables (rocky and water-rich planets) | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19221214.svg)](https://doi.org/10.5281/zenodo.19221214) |

## Overview

Interior modeling of rocky and water-rich exoplanets requires the thermodynamic properties of core, mantle, and volatile-layer materials over many orders of magnitude in pressure and temperature. PALEOS consolidates published equations of state for iron, MgSiO₃, and H₂O into a single validated toolkit with automatic phase selection, consistent reference states, and a uniform interface across all materials and phases.

PALEOS can be used in two ways:

1. Lookup tables: precomputed grids of thermodynamic quantities, ready to load and interpolate. They suit speed-critical applications such as interior structure integration or MCMC retrievals.
2. Python API: evaluation of the equation of state at any (P, T) point, with automatic phase selection. It suits exploratory work, plotting, and quantities at points off a table grid.

## Materials and phases

### Iron (Fe)

Five phases cover the planetary core phase diagram: α-bcc, δ-bcc, and γ-fcc (Dorogokupets et al. 2017), ε-hcp (Miozzi et al. 2020 below 210 GPa and Hakim et al. 2018 above 410 GPa, blended in between), and liquid (Luo et al. 2024). The solid phase boundaries follow Dorogokupets et al. (2017) and the melting curve follows Anzellini et al. (2013). The reference entropy $S_0$ of each phase is set so that entropy rises on heating across every solid–solid boundary crossed on heating and on melting along the Anzellini et al. (2013) curve. The reference energies $U_0$ then give γ-fcc, the Miozzi et al. (2020) ε-hcp, and the liquid equal Gibbs energies at the fcc–hcp–liquid triple point (98.5 GPa, 3712 K), where the three phases that dominate planetary cores meet. The constants of the Hakim et al. (2018) ε-hcp are fitted to equal hcp and liquid Gibbs energies along the melting curve from 410 GPa to 1.3 TPa.

### Magnesium silicate (MgSiO₃)

Six phases cover the planetary mantle: three pyroxene polymorphs (low-pressure clinoenstatite, orthoenstatite, and high-pressure clinoenstatite, from Sokolova et al. 2022), bridgmanite (Wolf et al. 2015), post-perovskite (Sakai et al. 2016), and liquid (Wolf & Bower 2018, with the parameters of Luo & Deng 2025). The pyroxene boundaries follow Sokolova et al. (2022), the pyroxenes give way to bridgmanite at 12 GPa, and the bridgmanite to post-perovskite boundary follows Ono & Oganov (2005). The melting curve combines Belonoshko et al. (2005) below 2.55 GPa with Fei et al. (2021) above. The reference entropies keep entropy rising across every solid–solid boundary crossed on heating and match the fusion entropy of Stebbins et al. (1984), $\Delta S_\mathrm{fusion} = 41.99\,\mathrm{J/(mol\cdot K)}$ at 1 bar and 1831 K. The reference energies give bridgmanite, post-perovskite, and the liquid equal Gibbs energies at their triple point (155.7 GPa, 6168 K), where the Ono & Oganov (2005) boundary meets the Fei et al. (2021) melting curve. The three pyroxenes share one shift of their Sokolova et al. (2022) energies, which gives orthoenstatite and the liquid equal Gibbs energies at 1 bar and 1831 K.

### Water (H₂O)

Water comes from the AQUA equation of state (Haldemann et al. 2020), which covers the ice polymorphs Ih through X, liquid, vapor, and supercritical and superionic water. AQUA was built with the published Mazevet et al. (2019) free-energy fit, which it uses for supercritical and superionic water and for ice X above 631 GPa, blended with French & Redmer (2015) from 316 GPa. The authors later corrected the fit: they fixed a sign error in the first two terms of $F_T$ and raised the reference entropy from $S_0 = 4.9\,k_B\,n_\mathrm{at}$ to $9.8\,k_B\,n_\mathrm{at}$. The correction changes the free energy alone. PALEOS therefore shifts only the AQUA entropy, by $-\Delta F/T$, weighted by the blend AQUA uses to stitch the fit to its neighbors.

## Thermodynamic quantities

All materials provide the same seven quantities as functions of pressure (Pa) and temperature (K):

| Quantity                      | Symbol               | Method                           | Units         |
|-------------------------------|----------------------|----------------------------------|---------------|
| Density                       | $\rho$               | `density(P, T)`                  | kg/m³         |
| Specific internal energy      | $u$                  | `specific_internal_energy(P, T)` | J/kg          |
| Specific entropy              | $s$                  | `specific_entropy(P, T)`         | J/(kg·K)      |
| Isobaric heat capacity        | $C_P$                | `isobaric_heat_capacity(P, T)`   | J/(kg·K)      |
| Isochoric heat capacity       | $C_V$                | `isochoric_heat_capacity(P, T)`  | J/(kg·K)      |
| Thermal expansion coefficient | $\alpha$             | `thermal_expansion(P, T)`        | K⁻¹           |
| Adiabatic gradient            | $\nabla_\mathrm{ad}$ | `adiabatic_gradient(P, T)`       | dimensionless |

The method `phase(P, T)` returns the label of the stable phase.

Every material also provides its elastic moduli:

| Quantity                      | Symbol               | Method                           | Units         |
|-------------------------------|----------------------|----------------------------------|---------------|
| Isothermal bulk modulus       | $K_T$                | `isothermal_bulk_modulus(P, T)`  | Pa            |
| Adiabatic bulk modulus        | $K_S$                | `adiabatic_bulk_modulus(P, T)`   | Pa            |
| Unrelaxed shear modulus       | $\mu$                | `shear_modulus(P, T)`            | Pa            |

The bulk moduli follow from the equation of state of each phase. The shear modulus is the unrelaxed (infinite-frequency) modulus that a Maxwell or Andrade body needs. The relaxed shear modulus of a liquid is zero. The shear models and their sources are listed in `paleos/shear.py`. The shear modulus is NaN for water and ice, which have no shear model yet, for post-perovskite above about 3.9 TPa, and for solids that are mechanically unstable.

## Installation

```bash
git clone https://github.com/maraattia/PALEOS.git
cd PALEOS
pip install -e .
```

## Usage

### Option 1: Lookup tables

The precomputed equation of state tables are hosted on [Zenodo](https://doi.org/10.5281/zenodo.19000315) as plain-text, whitespace-delimited files. Every file opens with a header of lines starting with `#`: the release and its DOI, the generating commit, the grid, the columns and phase codes, the sources, the measured interpolation error, the known limits, and a Python example that loads the table. Read the header of a table before using it.

Each material has a pressure–temperature (P-T) table and a pressure–entropy (P-S) table built from it. The P-T tables are log-uniform in $P$ and $T$ at 150 points per decade (ppd), and Fe and MgSiO₃ also come at 600 ppd. Bilinear interpolation of the 150 ppd tables in $(\log_{10} P, \log_{10} T)$ reproduces the density with a 99th-percentile relative error of $2 \times 10^{-5}$ (Fe), $2 \times 10^{-4}$ (MgSiO₃), and $10^{-3}$ (H₂O). The 600 ppd tables bring this down to $7 \times 10^{-7}$ and $7 \times 10^{-6}$, for workflows where the derivatives ($\alpha$, $C_P$, $\nabla_\mathrm{ad}$) need tighter accuracy.

| Table                                    | Material | P range          | T range     | Resolution |
|------------------------------------------|----------|------------------|-------------|------------|
| `paleos_iron_eos_table_pt.dat`           | Fe       | 1 bar – 100 TPa  | 100 – 10⁵ K | 150 ppd    |
| `paleos_iron_eos_table_pt_highres.dat`   | Fe       | 1 bar – 100 TPa  | 100 – 10⁵ K | 600 ppd    |
| `paleos_mgsio3_eos_table_pt.dat`         | MgSiO₃   | 1 bar – 100 TPa  | 100 – 10⁵ K | 150 ppd    |
| `paleos_mgsio3_eos_table_pt_highres.dat` | MgSiO₃   | 1 bar – 100 TPa  | 100 – 10⁵ K | 600 ppd    |
| `paleos_water_eos_table_pt.dat`          | H₂O      | 1 μbar – 100 TPa | 100 – 10⁵ K | 150 ppd    |

The P-T tables have 13 columns: `P`, `T`, `rho`, `u`, `s`, `cp`, `cv`, `alpha`, `nabla_ad`, `phase`, `K_T`, `K_S`, `mu`. The water table adds the AQUA columns `mmw`, `x_ion`, and `x_d` after `phase`.

The P-S tables (`paleos_<material>_eos_table_ps.dat` and `paleos_<material>_eos_table_ps_highres.dat`, with no 600 ppd water table) share the pressure rows of the P-T table of the same material and resolution. Their entropy nodes are $s_k = S_0 \sinh(k\,\Delta u)$, linear near $s = 0$ and logarithmic beyond, with $S_0$ and $\Delta u$ given in each header. Interpolate them bilinearly in $(\log_{10} P, \mathrm{asinh}(s/S_0))$. The columns are `P`, `s`, and `T`, then the other P-T columns in the same order, and `x`. At every first-order transition of Fe and MgSiO₃ the P-S table holds a coexistence band at $T = T_\mathrm{tr}(P)$. In a band, `x` is the mass fraction of the high-entropy phase, $\rho$ and $u$ follow the lever rule, and the heat capacities, $\alpha$, and the moduli are NaN. Nodes where an isobar reaches the same entropy twice carry the phase label `multivalued`. [Pull request #15](https://github.com/maraattia/PALEOS/pull/15) records the design of these tables.

Loading and interpolating a table:

```python
import numpy as np
from scipy.interpolate import RegularGridInterpolator

# Grid parameters (see the file header for exact values)
n_P, n_T = 1351, 451
P_min, P_max = 1e5, 1e14       # Pa
T_min, T_max = 100.0, 1e5      # K

# Load
cols = ['P', 'T', 'rho', 'u', 's', 'cp', 'cv', 'alpha', 'nabla_ad', 'phase', 'K_T', 'K_S', 'mu']
data = np.genfromtxt('paleos_iron_eos_table_pt.dat',
                     names=cols, dtype=None, encoding='utf-8')

# Reconstruct the full regular grid, with NaN in the omitted cells
log_P = np.linspace(np.log10(P_min), np.log10(P_max), n_P)
log_T = np.linspace(np.log10(T_min), np.log10(T_max), n_T)
i = np.rint((np.log10(data['P']) - log_P[0]) / (log_P[1] - log_P[0])).astype(int)
j = np.rint((np.log10(data['T']) - log_T[0]) / (log_T[1] - log_T[0])).astype(int)
rho = np.full((n_P, n_T), np.nan)
rho[i, j] = data['rho']

# Interpolate
interp = RegularGridInterpolator((log_P, log_T), rho)
rho_query = interp([[np.log10(100e9), np.log10(4000)]])[0]
```

Some grid points are omitted from the tables. In the MgSiO₃ tables they are the points where the liquid equation of state has no solution, mostly in the low-pressure, high-temperature vapor and supercritical regime that PALEOS does not cover. In the Fe tables they are the points where the Grüneisen parameter of the liquid falls below 2/3, at low pressure and high temperature, where its fitted thermal pressure has faded. Reconstruct the full rectangular grid with NaN in the omitted cells before building an interpolator, as in the example above.

### Option 2: Python API

PALEOS has one high-level class per material, which selects the stable phase at each query. Create one object per material and query it at any (P, T).

Fe:

```python
from paleos.iron_eos import IronEoS

fe = IronEoS()

rho   = fe.density(200e9, 4000)
phase = fe.phase(200e9, 4000)                    # 'solid-epsilon'
cp    = fe.isobaric_heat_capacity(200e9, 4000)
s     = fe.specific_entropy(200e9, 4000)
```

MgSiO₃:

```python
from paleos.mgsio3_eos import MgSiO3EoS

mg = MgSiO3EoS()

rho   = mg.density(50e9, 2000)
phase = mg.phase(50e9, 2000)                      # 'solid-brg'
s     = mg.specific_entropy(50e9, 2000)
u     = mg.specific_internal_energy(50e9, 2000)
```

H₂O, which needs the path to the AQUA P-T table (not bundled with PALEOS):

```python
from paleos.water_eos import WaterEoS

h2o = WaterEoS('/path/to/AQUA_PT_table.dat')

rho   = h2o.density(50e9, 2000)
phase = h2o.phase(50e9, 2000)                     # 'solid-ice-VII'
alpha = h2o.thermal_expansion(50e9, 2000)
```

### Mass–radius tables

Precomputed mass–radius relations for rocky and water-rich planets are hosted on [Zenodo](https://doi.org/10.5281/zenodo.19221214). The archive contains one `.dat` file per surface temperature, in the folders `rocky/` and `water/`.

| Family | Composition | CMF or WMF values | T_surf range | Files |
|--------|-------------|-------------------|--------------|-------|
| Rocky | Fe core and MgSiO₃ mantle | 22 CMF (0.00–1.00, including the Earth-like 0.325) | 300–4000 K (9 values) | 9 |
| Water-rich | H₂O layer over an Earth-like rocky interior | 20 WMF (0.05–1.00) | 300–1000 K (8 values) | 8 |

All models use a surface pressure of 1 bar, adiabatic temperature profiles, and 50 log-uniform masses from 0.1 to 100 M⊕. Each file has three columns: `CMF` (or `WMF`), `M_earth`, and `R_earth`.

Loading a table:

```python
import pandas as pd

df = pd.read_csv('paleos_mr_rocky_T300K.dat', comment='#', skip_blank_lines=True)
# columns: CMF, M_earth, R_earth
```

### Phase labels

All modules use the same `solid-*` and `liquid` naming:

- Fe: `solid-alpha`, `solid-delta`, `solid-gamma`, `solid-epsilon`, `liquid`
- MgSiO₃: `solid-lpcen`, `solid-en`, `solid-hpcen`, `solid-brg`, `solid-ppv`, `liquid`
- H₂O: `solid-ice-Ih`, `solid-ice-II`, `solid-ice-III`, `solid-ice-V`, `solid-ice-VI`, `solid-ice-VII`, `solid-ice-X`, `vapor`, `liquid`, `supercritical`

The `phase` column of the iron tables adds the lattice to the solid labels: `solid-alpha-bcc`, `solid-delta-bcc`, `solid-gamma-fcc`, `solid-epsilon-hcp`.

## License

PALEOS is released under the BSD 3-Clause License (see [LICENSE](LICENSE)).

## Acknowledgements

PALEOS is developed by Mara Attia, with AI assistance from Claude (Anthropic) under the author's direction. The author designs, steers, and verifies every part of the code, tables, and documentation, and is responsible for this work.

## Contact

Mara Attia, maraaattia@gmail.com
