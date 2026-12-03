# GaiaRVs user guide

The Gaia RVS window (845–872 nm, resolving power ≈ 11 500) is designed for the
Ca II triplet of cool stars. Hot stars (O to early F) show there only the
**Paschen series** (P13 at 866.7 nm and the lines crowding towards the series
limit), the Ca II triplet in A–F stars, and the interstellar band at 862 nm. The
lines are broad (rotation, Stark broadening) and few, and cross-correlation with
a cool-star template is unreliable. `gaiarvs` therefore fits a **line model with one common velocity**
(equations in the module documentation of `gaiarvs.rv`):

* the lines come from a list of rest wavelengths (vacuum, Å): by default Paschen P11–P24 and
  the Ca II triplet, each *group* with one free strength (negative for emission);
* the profile is a Voigt function with shared Gaussian and Lorentzian widths (km/s);
* a Legendre polynomial continuum is fitted with the lines;
* strengths and continuum are linear and eliminated; the velocity and the widths come from a global grid search
  in velocity followed by least squares, with the least-squares error, scaled by √(χ²/dof) when it exceeds 1.

```python
from gaiarvs import simulate_spectrum, measure_rv, measure_many, to_radial_velocity

spec = simulate_spectrum(42.0, snr=30, seed=1)     # or: read_spectrum("rvs_spectrum.csv")
res = measure_rv(spec)
print(res.summary())             # RV, error, chi2, widths, strengths, flags
fig = res.plot()                 # data, model, residuals and the chi2 profile in velocity

epochs = [simulate_spectrum(v, snr=30, seed=i, time=2459000.0 + 7 * i, name=f"ep{i}")
          for i, v in enumerate([-30, 10, 50, 20])]
table = measure_many(epochs)                     # an astropy Table, one row per spectrum
rv_data = to_radial_velocity(table, instrument="RVS", orbit="AB")   # a combofit RadialVelocity data set
```

From the command line, for tables with `wavelength`, `flux` and (optionally) `flux_error` columns:

```bash
gaiarvs star_*.csv --times 2459000.1 2459007.2 2459014.0 ... --out rvs.csv --plots plots/
```

## Cross-correlation

`measure_rv(spec, method="ccf")` (CLI: `--method ccf`) computes the classic normalised cross-correlation with a rest-frame
template, `template=(wave, flux)`; by default the Paschen/Ca II template of `gaiarvs.ccf.default_template`, whose
line balance and widths are assumptions. The peak is refined with a parabola and the error is the
maximum-likelihood one (curvature of χ², scaled by √(χ²/dof) when above 1). In simulations, the pulls have unit width
(Zucker's formula did not, and is not used). The result also gives the width of the CCF and of the **autocorrelation of
the template**, `res.meta["ccf_width_ratio"]`: about 1 for a matched template; above 1.5 the flag `broad` is set
(template too narrow for the star's rotation, or blended lines of a binary). The fit (default) additionally
measures the widths and strengths and is preferable for a star whose line shapes are unknown; the CCF is the choice when a
good template (e.g. a synthetic spectrum of the right Teff, log g and vsini) exists.

## Things to know

* **The frame of the spectrum.** The measured velocity is relative to the frame of the wavelengths. If the spectrum was
  already shifted to the rest frame with a velocity, give it as `rv_applied` (`Spectrum(..., rv_applied=...)`,
  `--rv-applied`): the table then reports `rv + rv_applied`. Check the documentation of your Gaia data product
  for the frame of its wavelengths; the code cannot know it.
* **Wavelengths** are in Å internally; `read_spectrum` converts from the column unit (Gaia: nm). The line list is in
  vacuum wavelengths; the Gaia RVS wavelengths should be compared with the data release documentation if
  you need sub-km/s zero points.
* **Zero point.** No Gaia magnitude- or temperature-dependent velocity correction is applied. Hot-star RVS velocities
  have known systematic trends with magnitude, which must be calibrated against reference velocities for your sample
  before combining with other instruments; the `RadialVelocity` instrument name (combofit) lets the fit absorb an offset.
* **Interstellar band.** ±4 Å around 862 nm is masked (`mask_dib=False` to keep it).
* **Flags.** `weak`: the lines are detected below 5σ; `flat`: the velocity profile varies by less than Δχ² = 25 over the search range; `ambiguous`: another velocity more than 100 km/s away has
  Δχ² < 9 (re-measure with a narrower `vrange`); `edge`: the solution is at the limit of `vrange`; `clipped`:
  outlying pixels were rejected. `to_radial_velocity` leaves out `weak`, `flat`, `ambiguous`, `edge` and `noisy` by default.
* **Low signal-to-noise ratio** (below ≈ 10 per pixel): fix the widths (`fix_widths=(sigma, gamma)`, from a brighter epoch
  of the same star, since rotation does not change) and keep `tie_groups=True`.
* **A template.** `measure_rv(spec, template=(wave, flux))` replaces the line model by a rest-frame template (maximum-likelihood
  cross-correlation with an extra broadening). The template must have the right balance between the
  lines: in a test, a template with the Ca II triplet as deep as the Paschen lines, when it is three times weaker in the
  star, shifted the velocity by +24 km/s.
* **Binaries.** Lines of both components blend at this resolution unless their velocities differ by more than ≈ 100 km/s;
  the single-line model then gives a blended velocity. Check the residuals, and use `measure_rv` only for the
  SB1 (or for epochs near quadrature) unless you model the blend.
* **Validation.** The tests recover simulated velocities between −310 and +410 km/s and show that the errors are
  calibrated (pulls of unit width) for the line model on data generated with it, and unbiased for a template of different
  line shape. On real Gaia DR4 epoch spectra only the plumbing and the line positions have been checked (see the last section); the velocities have
  not been compared with published velocities of standard stars: do that before relying on them.

## Gaia DR4 epoch spectra (golden sample)

`gaiarvs.dr4.RvsArchive` reads `RvsEpochSpectrumGoldenSample` through its index (`idx_epoch_spectrum_rvs`). One row of the Parquet files
is one epoch spectrum (a transit): `flux` and `flux_error` (961 pixels, NaN where missing), `obs_time_rv`, `is_contaminated`.
`XpEpochSpectrumGoldenSample` is the XP (BP/RP) product, not RVS.

```py
from gaiarvs.dr4 import RvsArchive, read_targets
from gaiarvs.star import analyse_star

archive = RvsArchive("/STER/gaiaDR4/data/golden_sample")
spectra = archive.spectra(6056812569338978176)          # list of Spectrum, time = BJD(TDB), sorted
an = analyse_star(6056812569338978176, spectra, period=95.9)
an.table, an.summary                                     # per-epoch table; mean RV, scatter, chi2 of a constant velocity
```

What the files do not say (the grid and the vacuum wavelengths are documented; the frame is not):

* **Wavelength grid**: 8460 + 0.25 *i* Å (846-870 nm, step 0.025 nm, 961 pixels). This is the grid documented by Gaia DR4 for the epoch spectra
  ([CU6 epoch data products](https://gea.esac.esa.int/archive/documentation/GDR4/Data_processing/chap_cu6spe/sec_cu6spe_intro/ssec_cu6spe_epochdataprod.html)):
  each CCD spectrum of a transit is normalised, interpolated onto it, and the (up to three) spectra are averaged. `RvsArchive(wave0=, step=)` changes it.
* **Vacuum**: the wavelengths are vacuum wavelengths, as are the line wavelengths of `gaiarvs.lines`. This agrees with the data: stacking the epochs of
  several hot stars shows P15, P14 and P13 at 8547.8, 8600.5 and 8667.0 Å, against the vacuum values 8547.78, 8600.81 and 8667.45 Å (the air values
  are 2.4 Å lower).
* **Frame**: velocities are relative to the frame of the grid. On the one star tested there is no yearly term in the velocities
  (K = 3 km/s at 365 d), which argues against an uncorrected barycentric motion, but `rv_applied` is there if one is needed.
* **Time**: `obs_time_rv` is JD(TCB) minus 2455197.5 (VOTable header of the files), converted to BJD(TDB).

Choices in `analyse_star`:

* The line widths are fitted once per star (median over the well-measured epochs) and held fixed for every epoch (`consistent_widths`).
  On a real star this cut the scatter of the velocities from 15.7 to 12.7 km/s and χ² from 197 to 128 (34 epochs).
* Epochs with an error above `max_err` (50 km/s) get the flag `noisy` and are excluded from the summary.
* **The zero point is model dependent.** For the same 34 epochs the mean velocity was -54 km/s (σ = 8, γ = 450 km/s), -34 (σ = 60, γ = 250),
  -12 (constant continuum) and -15 (cross-correlation with the default template). Broad overlapping Stark wings make the absolute
  velocity uncertain by tens of km/s; the changes between epochs are far more robust. Do not compare absolute velocities with other instruments
  without calibrating on stars of known velocity.
* On a bright target (G = 7.3, S/N about 80 per pixel) the velocities vary significantly (χ² = 384 for 67 dof) but not at the catalogued period; a
  faint one (G = 11, S/N about 10) gives no usable velocity, which the flags report.

## Saved results and combofit

Each star's analysis is saved in `<results folder>/stars/<source_id>/` (`gaiarvs.store`): `epochs.csv`, `combofit_rv.csv`, `combofit_rv.yaml`,
`summary.json`, `fits.json` and `analysis.npz` (no pickle). `load_analysis(out, source_id)` returns the :class:`StarAnalysis` with every array needed
to redraw the diagnostics; `saved_summaries(out)` lists what exists. In the GUI, analysing a saved star again asks whether to show the existing
results or overwrite them; `run_batch(..., skip_existing=True)` and `gaiarvs-dr4 --skip-existing` keep the saved results.

**combofit.** `combofit_rv.csv` (usable epochs only): `bjd` = BJD(TDB), `rv` and `err` in km/s, `comp` = 1. `combofit_rv.yaml` is the entry for the
`data:` section of a combofit configuration:

```yaml
- type: rv
  file: combofit_rv.csv
  instrument: GaiaRVS
  orbit: AB                  # the label of your orbit
  columns: {t: bjd, rv: rv, err: err, component: comp}
  time: {format: jd, scale: tdb, reference: barycentric}
  jitter: true
```

`GaiaRVS.gamma`, the systemic velocity of this instrument, absorbs the zero point of the velocities (model dependent by tens of km/s); `jitter`
absorbs the extra scatter of the epochs. From Python: `combofit.config.dataset_from_config(spec, base_dir=folder)`, or
`gaiarvs.to_radial_velocity(table)` on a table of epochs (same instrument label and the same flag selection as the files).

## Output of the batch

`rvs_epochs.csv`, one row per epoch: `name` (source_transit), `time` (BJD TDB), `rv` (km/s, frame of the grid plus `rv_applied`), `rv_err`,
`chi2red`, `significance` (σ of the lines against a flat continuum), `flags` (`weak`, `flat`, `ambiguous`, `edge`, `clipped`, `noisy`), the fitted
`sigma`/`gamma` widths (km/s) and `widths_fixed`, and `source_id`.

`rvs_summary.csv`, one row per star: `n_epochs`, `n_used` (epochs without a bad flag), `rv_mean` and `rv_mean_err` (weighted), `rv_std`, `rv_ptp`,
`median_err`, `chi2_const`, `dof` and `p_const` (test of a constant velocity), `t_span`, `median_significance`, `period`.

Command-line options of `gaiarvs-dr4`: `--targets`, `--ids`, `--data`, `--out`, `--method {fit,ccf}`, `--vrange`, `--rv-applied`, `--keep-contaminated`,
`--free-widths`, `--workers`, `--plots`, `--skip-existing`, `--backend {auto,pyarrow,lookup}`, `--no-cache`.
