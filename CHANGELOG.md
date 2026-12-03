# Changelog

## Unreleased

* New flag `flat`: the velocity profile varies by less than Δχ² = 25, so no velocity is preferred; left out by default like `weak`.
* `RVResult.grid_chi2` (and the χ² panel of the plots) is now a Δχ² in calibrated units; it was in the raw units of the data, which for spectra without errors is arbitrary.

## 0.2.0

* Gaia DR4 RVS epoch spectra: reader (`RvsArchive`, `read_targets`), per-star analysis (`analyse_star`) and batch (`run_batch`, `gaiarvs-dr4`).
* GUI (`gaiarvs-gui`): target table, click-to-analyse, diagnostic windows (RV curve, epoch fit, dynamic spectrum, epoch table), batch dialog.
* Every analysis is saved in a results folder; re-analysing a saved star asks whether to show the existing results or overwrite them.
* combofit-ready outputs per star (`combofit_rv.csv`, `combofit_rv.yaml`).
* Cross-correlation method (`method="ccf"`); velocity profile recomputed at the final widths; `RVResult.plot` draws on a given figure.
* The Gaia DR4 reader and the GUI need pyarrow and pandas (`pip install pyarrow pandas`; also available as the extra `dr4`). To update: `pip install --upgrade --force-reinstall --no-deps git+https://github.com/hsana/GaiaRVs.git`.

## 0.1.0

* First version: Paschen / Ca II line-model fit with a common velocity, spectrum readers, simulator, `gaiarvs` command.
