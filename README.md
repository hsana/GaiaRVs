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

```bash
pip install -e .            # then, for the tests: pip install -e ".[test]" && pytest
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
