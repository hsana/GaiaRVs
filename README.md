# GaiaRVs

Radial velocities of **hot stars** (O to early F) from Gaia RVS spectra (845–872 nm), with a GUI and batch mode for the Gaia DR4 epoch spectra.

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
pip install -e .
pip install pyarrow pandas pytest
MPLBACKEND=Agg pytest -q        # the tests should all pass
```

For the Gaia DR4 epoch spectra and the GUI also install pyarrow and pandas (they are not needed for single spectra):

```bash
pip install pyarrow pandas
```

The GUI uses Tk, which comes with Python (with conda: `conda install tk`).

**Updating.** Use the same environment as for the installation (a clone only needs `git pull`):

```bash
pip install --upgrade --force-reinstall --no-deps git+https://github.com/hsana/GaiaRVs.git
gaiarvs --version
```

(The commands have no quotation marks on purpose: copy them as they are, and make sure the text is not converted to "smart" quotes.)

Check the command line with `gaiarvs --help`. To turn the velocities into a
[combofit](https://github.com/hsana/combofit) data set for orbit fitting, also install combofit
(`pip install git+https://github.com/hsana/combofit.git`); otherwise `to_radial_velocity` raises an ImportError.
If the repository is private, you need to be a collaborator and have GitHub access set up on your machine
(a token, or SSH: `pip install git+ssh://git@github.com/hsana/GaiaRVs.git`).

## Gaia DR4 epoch spectra: GUI and batch

For the golden-sample RVS epoch spectra on `/STER` (one spectrum per transit of each source) and a target list:

```bash
gaiarvs-gui                                     # defaults: /STER/GaiaBH/high_prob_stars.csv and /STER/gaiaDR4/data/golden_sample
gaiarvs-gui --targets mylist.csv --data /path/to/golden_sample
gaiarvs-dr4 --out results --plots               # the same analysis for the whole list, without GUI
gaiarvs-dr4 --ids 6056812569338978176 --out one_star
```

**GUI.** The table lists the targets (with the number of RVS epochs found in the index). Select a star and press *Analyse selected star*
(or double-click it): all its epochs are measured and four windows open:

* **RV curve**: velocity against time and, when the list has `P_days`, against phase; click a point to see its fit;
* **Epoch fit**: spectrum, model, residuals and the χ² profile in velocity of one epoch (previous / next);
* **Dynamic spectrum**: all epochs as an image, with the Paschen lines drawn at the measured velocities;
* **Epoch table**: the numbers (save as CSV); selecting a row shows its fit.

Every window has the matplotlib toolbar (zoom, pan, save). *Batch…* analyses the selected stars, the filtered list or all stars with
spectra, in parallel processes, with progress and cancel, and writes `rvs_epochs.csv` (one row per epoch), `rvs_summary.csv` (one row per star:
weighted mean velocity, scatter, χ² of a constant velocity) and, optionally, PNG diagnostics per star. Double-click a star of the result window to
open its windows. The options of the main window (method, velocity range, frame shift, contaminated epochs, common line widths) apply to both.

**Saved results.** Every analysis, from the GUI or a batch, is saved in the *results folder* (default `~/gaiarvs_output`; set it in the
main window or with `--out`), in `stars/<source_id>/`; stars with saved results have a ✓ in the table and show their summary when the list is loaded.
Analysing such a star again asks whether to **show the existing results** (redraws every diagnostic from disk, nothing is recomputed) or to
**re-analyse and overwrite** them; a batch asks the same for the stars that already have results (keep them, or overwrite; `--skip-existing` on the
command line). Per star:

| file | content |
|---|---|
| `epochs.csv` | all epochs and all columns |
| `combofit_rv.csv`, `combofit_rv.yaml` | the usable epochs as a **combofit** radial-velocity data set, and the `data:` entry that reads it |
| `summary.json`, `fits.json`, `analysis.npz` | summary, options, date, and the spectra and fitted models (to redraw the diagnostics) |

**Using the results in combofit.** `combofit_rv.csv` has the columns `bjd` (BJD TDB), `rv`, `err` (km/s) and `comp` (=1), and the YAML is a combofit
`data:` entry (`type: rv`, `time: {format: jd, scale: tdb, reference: barycentric}`, `instrument: GaiaRVS`, `jitter: true`); the tests load them with
`combofit.config.dataset_from_config`. Set `orbit:` to your orbit label and fix the `file` path. Because the absolute velocity is model dependent,
`GaiaRVS.gamma` (free in the fit) absorbs the zero point and only the changes between epochs constrain the orbit.

**Reading the data.** `gaiarvs.dr4.RvsArchive` reads the Parquet files through their index (filtered reads by default; `backend="lookup"` uses
`gaia_lookup.EpochIndex` from `/STER/gaiaDR4/data/gaia_lookup`, with identical results but a ~25 s start-up) and caches each star's spectra in
`~/.cache/gaiarvs`. Contaminated epochs are skipped by default.

**Things to know about these data** (details in [docs/guide.md](docs/guide.md)):

* The wavelength grid is not in the files; it is the one documented by Gaia DR4 (846-870 nm, step 0.025 nm, 961 pixels). Whether it is vacuum or air is not stated
  (the Paschen lines of hot stars fall within 0.5 Å of their vacuum wavelengths, so probably vacuum), and neither is the frame (barycentric or not):
  use *frame shift* if a correction is needed.
* The absolute velocity of such broad Paschen lines depends on the line-profile model by tens of km/s (on one test star, from -54 to -12 km/s for different
  widths and continuum). **Use the changes of velocity between epochs**, not the zero point.
* Epochs with a velocity error above 50 km/s are flagged `noisy` and left out of the summaries (faint stars at G > 11 are mostly noise).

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

**Status: alpha.** The errors are calibrated on simulated spectra. On real DR4 epoch spectra the pipeline runs end to end and the Paschen
lines are tracked correctly, but the velocities have not been compared with reference velocities, no magnitude-dependent zero-point is applied, and
the absolute velocity is model dependent (see above).

BSD 3-Clause licence.
