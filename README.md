# GaiaRVs

Radial velocities of **hot stars** (O to early F) from Gaia RVS spectra (845–872 nm).

In this window hot stars show only the broad Paschen series (P13 at 866.7 nm and the lines towards the series
limit), the Ca II triplet in A–F stars and the interstellar band at 862 nm, so cross-correlation with a cool-star
template is unreliable. GaiaRVs offers two methods:

* **line-model fit** (default): Voigt lines of the Paschen series and the Ca II triplet with one common velocity,
  one strength per line group, shared widths and a polynomial continuum; global velocity grid, then least squares;
* **cross-correlation** (`method="ccf"`): normalised CCF with a rest-frame template, maximum-likelihood errors, and
  the CCF width compared with the template's autocorrelation to flag broad or blended lines.

Both give calibrated errors (checked by simulation) and quality flags (`weak`, `ambiguous`, `edge`, `clipped`, `broad`).

## Installation

GaiaRVs needs Python 3.10 or newer (numpy, scipy, astropy, matplotlib). It is not on PyPI: install it from GitHub.

```bash
# optional: a fresh environment
micromamba create -n gaiarvs python=3.12 numpy scipy astropy matplotlib pip -c conda-forge
micromamba activate gaiarvs

# install from GitHub
pip install git+https://github.com/hsana/GaiaRVs.git
```

or, to modify the code, clone it and install in editable mode:

```bash
git clone https://github.com/hsana/GaiaRVs.git
cd GaiaRVs
pip install -e ".[test]"
MPLBACKEND=Agg pytest -q        # the tests should all pass
```

Check the command line with `gaiarvs --help`. To turn the velocities into a
[combofit](https://github.com/hsana/combofit) data set for orbit fitting, also install combofit
(`pip install git+https://github.com/hsana/combofit.git`); otherwise `to_radial_velocity` raises an ImportError.
If the repository is private, you need to be a collaborator and have GitHub access set up on your machine
(a token, or SSH: `pip install git+ssh://git@github.com/hsana/GaiaRVs.git`).

## Usage

```bash
gaiarvs star_*.csv --times 2459000.1 2459007.2 ... --out rvs.csv --plots plots/ [--method ccf]
```

```python
from gaiarvs import read_spectrum, measure_rv, measure_many

res = measure_rv(read_spectrum("rvs_spectrum.csv"))     # columns: wavelength (nm), flux, flux_error
print(res.summary()); res.plot()
```

`to_radial_velocity(table)` turns a table of epochs into a [combofit](https://github.com/hsana/combofit)
`RadialVelocity` data set for orbit fitting (optional dependency). See [docs/guide.md](docs/guide.md).

**Status: alpha.** Validated only on simulated spectra. It has not been compared with real Gaia RVS spectra and
published velocities, no Gaia magnitude-dependent zero-point is applied, and the frame of the input wavelengths
(barycentric or rest frame) must be given with `rv_applied`. The DR4 epoch-spectra reader has only been run on synthetic tables.

BSD 3-Clause licence.
