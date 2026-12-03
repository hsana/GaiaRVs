"""Saving and reloading the analysis of a star, so that results survive the session and can be redrawn without recomputing.

Layout: ``<out>/stars/<source_id>/`` with

* ``epochs.csv``: one row per epoch, all columns, readable anywhere;
* ``combofit_rv.csv`` and ``combofit_rv.yaml``: the epochs in use as a combofit radial-velocity data set (columns ``bjd``, ``rv``, ``err``,
  ``comp``; km/s; BJD TDB) and the entry of the ``data:`` section of a combofit configuration that reads it;
* ``summary.json`` (the summary, the options used and the date; small, scanned to list what exists) and ``fits.json`` + ``analysis.npz``
  (the spectra and the fitted models, to redraw every diagnostic plot). No pickle is used.
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from ._version import __version__
from .rv import RVResult
from .spectrum import Spectrum

__all__ = ["star_dir", "has_analysis", "save_analysis", "load_analysis", "saved_summaries", "write_combofit", "COMBOFIT_INSTRUMENT"]

#: Instrument label in the combofit data set: its systemic velocity ``GaiaRVS.gamma`` absorbs the zero point of these velocities.
COMBOFIT_INSTRUMENT = "GaiaRVS"

FORMAT = 1


def star_dir(out, source_id):
    """Folder of a star's results inside the results folder ``out``."""
    return Path(out) / "stars" / str(int(source_id))


def has_analysis(out, source_id):
    """True if results of this star are saved in ``out``."""
    d = star_dir(out, source_id)
    return (d / "summary.json").exists() and (d / "fits.json").exists() and (d / "analysis.npz").exists()


def _plain(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def _table_to_columns(table):
    return {c: [_plain(v) if isinstance(v, np.generic) else v for v in table[c]] for c in table.colnames}


_YAML = """# Gaia DR4 {sid}: velocities from the RVS epoch spectra, for combofit (gaiarvs {version}).
# Paste under `data:` in a combofit configuration (paths are relative to that file: adjust `file`), or use as it is with
#   combofit.config.dataset_from_config(spec, base_dir=<this folder>).
# The absolute velocity of broad Paschen lines is model dependent by tens of km/s: {inst}.gamma (the systemic velocity of this
# instrument, free in the fit) absorbs the zero point, and `jitter` the extra scatter; only the changes between epochs constrain the orbit.
- type: rv
  file: combofit_rv.csv
  instrument: {inst}
  orbit: AB                  # the label of your orbit
  columns: {{t: bjd, rv: rv, err: err, component: comp}}
  time: {{format: jd, scale: tdb, reference: barycentric}}      # bjd is BJD(TDB)
  jitter: true
  noise: gaussian
"""


def write_combofit(an, folder):
    """Write ``combofit_rv.csv`` / ``combofit_rv.yaml`` (epochs in use) into ``folder``; remove them if no epoch is usable."""
    from astropy.table import Table
    folder = Path(folder)
    csv, yml = folder / "combofit_rv.csv", folder / "combofit_rv.yaml"
    u = an.used if len(an.table) else np.zeros(0, bool)
    if not u.any():
        for f in (csv, yml):
            f.unlink(missing_ok=True)
        return None
    t = an.table
    out = Table(dict(bjd=np.asarray(t["time"], float)[u], rv=np.asarray(t["rv"], float)[u], err=np.asarray(t["rv_err"], float)[u],
                     comp=np.ones(int(u.sum()), dtype=int)))
    out["bjd"].info.format = ".6f"
    out["rv"].info.format = ".3f"
    out["err"].info.format = ".3f"
    out.write(csv, format="ascii.csv", overwrite=True)
    yml.write_text(_YAML.format(sid=an.source_id, version=__version__, inst=COMBOFIT_INSTRUMENT))
    return csv


def save_analysis(an, out):
    """Write a :class:`StarAnalysis` into ``out`` (replacing earlier results of the star); returns the star's folder."""
    d = star_dir(out, an.source_id)
    d.mkdir(parents=True, exist_ok=True)
    if len(an.table):
        an.table.write(d / "epochs.csv", format="ascii.csv", overwrite=True)
    arrays, fits = {}, []
    for i, (s, r) in enumerate(zip(an.spectra, an.results)):
        arrays[f"s{i}_wave"] = np.asarray(s.wave, dtype=np.float64)
        arrays[f"s{i}_flux"] = np.asarray(s.flux, dtype=np.float32)
        arrays[f"s{i}_err"] = np.asarray(s.err, dtype=np.float32)
        rec = dict(name=s.name, time=s.time, rv_applied=s.rv_applied, meta=s.meta, result=None)
        if r is not None:
            arrays[f"r{i}_model"] = np.asarray(r.model, dtype=np.float32)
            arrays[f"r{i}_cont"] = np.asarray(r.continuum, dtype=np.float32)
            arrays[f"r{i}_used"] = np.asarray(r.used, dtype=bool)
            arrays[f"r{i}_gv"] = np.asarray(r.grid_v, dtype=np.float64)
            arrays[f"r{i}_gchi"] = np.asarray(r.grid_chi2, dtype=np.float32)
            rec["result"] = dict(rv=r.rv, err=r.err, rv_applied=r.rv_applied, params=r.params, amplitudes=r.amplitudes, chi2=r.chi2,
                                 dof=r.dof, error_scale=r.error_scale, significance=r.significance, flags=list(r.flags),
                                 name=r.name, time=r.time, err_bootstrap=r.err_bootstrap)
        fits.append(rec)
    write_combofit(an, d)
    np.savez_compressed(d / "analysis.npz", **arrays)
    (d / "fits.json").write_text(json.dumps(dict(table=_table_to_columns(an.table), fits=fits), default=_plain))
    info = dict(format=FORMAT, saved=datetime.now().isoformat(timespec="seconds"), gaiarvs=__version__, source_id=an.source_id,
                period=an.period, options=an.options, summary=an.summary)
    (d / "summary.json").write_text(json.dumps(info, default=_plain, indent=1))
    return d


def _info(out, source_id):
    return json.loads((star_dir(out, source_id) / "summary.json").read_text())


def load_analysis(out, source_id):
    """Reload a saved analysis as a :class:`StarAnalysis` (with all the arrays needed for the diagnostic plots), or None."""
    from astropy.table import Table
    from .star import StarAnalysis
    if not has_analysis(out, source_id):
        return None
    d = star_dir(out, source_id)
    info = _info(out, source_id)
    if info.get("format") != FORMAT:
        return None
    body = json.loads((d / "fits.json").read_text())
    table = Table(body["table"]) if body["table"] and any(body["table"].values()) else Table()
    spectra, results = [], []
    with np.load(d / "analysis.npz") as z:
        for i, rec in enumerate(body["fits"]):
            sp = Spectrum(z[f"s{i}_wave"], z[f"s{i}_flux"].astype(float), z[f"s{i}_err"].astype(float), rec["time"], rec["name"],
                          rec["rv_applied"], rec["meta"])
            spectra.append(sp)
            r = rec["result"]
            results.append(None if r is None else RVResult(
                rv=r["rv"], err=r["err"], rv_applied=r["rv_applied"], params=r["params"], amplitudes=r["amplitudes"], chi2=r["chi2"],
                dof=r["dof"], error_scale=r["error_scale"], significance=r["significance"], flags=r["flags"], wave=sp.wave,
                flux=sp.flux, flux_err=sp.err, model=z[f"r{i}_model"].astype(float), continuum=z[f"r{i}_cont"].astype(float),
                used=z[f"r{i}_used"], grid_v=z[f"r{i}_gv"], grid_chi2=z[f"r{i}_gchi"].astype(float), name=r["name"],
                time=r["time"], err_bootstrap=r["err_bootstrap"]))
    opts = dict(info.get("options", {}))
    if "vrange" in opts:
        opts["vrange"] = tuple(opts["vrange"])
    return StarAnalysis(int(source_id), table, results, spectra, info["summary"], opts, info.get("period", np.nan))


def saved_summaries(out):
    """``{source_id: info}`` for every star with results in ``out`` (info: summary, options, date saved)."""
    found = {}
    root = Path(out) / "stars"
    if not root.is_dir():
        return found
    for d in root.iterdir():
        if d.name.isdigit() and has_analysis(out, int(d.name)):
            try:
                found[int(d.name)] = _info(out, int(d.name))
            except (OSError, ValueError):
                continue
    return found
