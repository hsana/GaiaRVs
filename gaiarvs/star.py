"""Analysis of all the epochs of one star, and batches of stars."""

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .rv import measure_rv

__all__ = ["BAD_FLAGS", "StarAnalysis", "analyse_star", "summarise", "run_batch"]

BAD_FLAGS = ("weak", "flat", "ambiguous", "edge", "noisy")


@dataclass
class StarAnalysis:
    """Velocities of all the epochs of one star: ``table`` (one row per epoch), ``results`` (the :class:`RVResult`
    of each epoch, or None where the fit failed), ``spectra``, ``summary`` (dict) and ``used`` (epochs without bad flags)."""
    source_id: int
    table: object
    results: list
    spectra: list
    summary: dict
    options: dict = field(default_factory=dict)
    period: float = np.nan

    @property
    def used(self):
        """Boolean array: epochs with a finite velocity and none of the flags weak, flat, ambiguous, edge, noisy."""
        return np.array([r is not None and not any(f in r.flags for f in BAD_FLAGS) and np.isfinite(r.err) for r in self.results])


def _row(r, spec, fixed=None):
    if r is None:
        return dict(name=spec.name, time=spec.time, rv=np.nan, rv_err=np.nan, chi2red=np.nan, significance=np.nan, flags="failed")
    row = r.as_row()
    if fixed is not None:
        row.update(sigma=fixed[0], gamma=fixed[1], widths_fixed=True)
    return row


def _measure(spec, **kw):
    try:
        return measure_rv(spec, **kw)
    except Exception:  # a failed epoch gets a row, not an exception
        return None


def analyse_star(source_id, spectra, period=np.nan, method="fit", vrange=(-400.0, 400.0), consistent_widths=True,
                 min_significance=8.0, max_err=50.0, **kw):
    """Measure every epoch of a star and summarise.

    With ``consistent_widths`` (line fit only) the line widths, which do not change from epoch to epoch,
    are taken as the median of the well-measured epochs (significance above ``min_significance`` and no bad flag, at least
    3 of them), and **all** epochs are refitted with these widths held fixed. On a real star this lowered the
    scatter of the velocities by 20%, since the widths, the continuum and the line wings are degenerate.

    The absolute velocity of broad, Stark-dominated Paschen lines depends on the profile model by tens of km/s (a test star:
    -54 to -12 km/s for different widths and continua); differences between epochs are far more reliable.
    Epochs whose velocity error exceeds ``max_err`` (km/s) get the flag ``noisy`` and stay out of the summary.
    Other keyword arguments go to :func:`measure_rv`.
    """
    from astropy.table import Table
    results = [_measure(s, method=method, vrange=vrange, **kw) for s in spectra]
    fixed = [None] * len(results)
    if method == "fit" and consistent_widths and kw.get("fix_widths") is None:
        good = [i for i, r in enumerate(results) if r is not None and r.significance >= min_significance
                and not any(f in r.flags for f in BAD_FLAGS) and "gamma" in r.params]
        if len(good) >= 3:
            sg = float(np.median([results[i].params["sigma"] for i in good]))
            gm = float(np.median([results[i].params["gamma"] for i in good]))
            for i in range(len(results)):
                results[i] = _measure(spectra[i], method=method, vrange=vrange, fix_widths=(sg, gm), **kw)
                fixed[i] = (sg, gm)
    for r in results:
        if r is not None and not (r.err <= max_err) and "noisy" not in r.flags:
            r.flags.append("noisy")
    rows = [_row(r, s, f) for r, s, f in zip(results, spectra, fixed)]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    table = Table(rows=[{k: r.get(k, np.nan if k != "widths_fixed" else False) for k in keys} for r in rows]) if rows else Table()
    an = StarAnalysis(int(source_id), table, results, list(spectra), {}, dict(method=method, vrange=vrange, **kw), float(period))
    an.summary = summarise(an)
    return an


def summarise(an):
    """Weighted mean velocity, scatter and the chi-squared test for a constant velocity, over the epochs in use."""
    from scipy.stats import chi2 as chi2dist
    t = an.table
    n = len(t)
    out = dict(source_id=an.source_id, n_epochs=n, n_used=0, rv_mean=np.nan, rv_mean_err=np.nan, rv_std=np.nan, rv_ptp=np.nan,
               median_err=np.nan, chi2_const=np.nan, dof=0, p_const=np.nan, t_span=np.nan, median_significance=np.nan,
               period=an.period)
    if n == 0:
        return out
    u = an.used
    rv, e = np.asarray(t["rv"], float)[u], np.asarray(t["rv_err"], float)[u]
    out["n_used"] = int(u.sum())
    out["median_significance"] = float(np.nanmedian(np.asarray(t["significance"], float)))
    if u.sum() >= 2:
        w = 1 / e ** 2
        m = float(np.sum(w * rv) / w.sum())
        c2 = float(np.sum(((rv - m) / e) ** 2))
        out.update(rv_mean=m, rv_mean_err=float(1 / np.sqrt(w.sum())), rv_std=float(np.std(rv, ddof=1)), rv_ptp=float(np.ptp(rv)),
                   median_err=float(np.median(e)), chi2_const=c2, dof=int(u.sum() - 1), p_const=float(chi2dist.sf(c2, u.sum() - 1)),
                   t_span=float(np.ptp(np.asarray(t["time"], float)[u])))
    return out


def _task(sid, spectra, period, opts, plot_dir, store_dir=None):
    """Worker of :func:`run_batch` (top level so that it can run in another process)."""
    an = analyse_star(sid, spectra, period, **opts)
    if store_dir:
        from .store import save_analysis
        save_analysis(an, store_dir)
    if plot_dir:
        from .plots import save_star_plots
        save_star_plots(an, plot_dir)
    tab = an.table
    tab["source_id"] = np.full(len(tab), sid, dtype=np.int64)
    return sid, tab, an.summary


def run_batch(source_ids, archive, out_dir, periods=None, workers=1, save_plots=False, progress=None, cancel=None,
              skip_contaminated=True, skip_existing=False, **opts):
    """Analyse many stars and write ``rvs_epochs.csv`` (one row per epoch) and ``rvs_summary.csv`` (one row per star).

    Each star's analysis is also saved in ``out_dir/stars/<source_id>/`` (see :mod:`gaiarvs.store`), so that it can be reloaded and its
    diagnostics redrawn.

    Parameters
    ----------
    source_ids : sequence of int
    archive : RvsArchive
    out_dir : path
        Created if needed; per-star diagnostic PNGs go to ``out_dir/plots`` when ``save_plots``.
    periods : dict, optional
        ``{source_id: period (d)}`` for the phase-folded plots.
    workers : int
        Stars analysed in parallel in this many processes (1: in this process).
    skip_existing : bool
        Keep the results already saved for a star (they are included in the tables) instead of analysing it again.
    progress : callable(str, float), optional
        Called with a message and the fraction done.
    cancel : threading.Event, optional
        Set it to stop after the stars under way.
    opts
        Keyword arguments of :func:`analyse_star` (``method``, ``vrange``, ``rv_applied`` ...).

    Returns
    -------
    (summary, epochs) : astropy Tables
    """
    from astropy.table import Table, vstack
    from concurrent.futures import ProcessPoolExecutor, as_completed
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plot_dir = str(out / "plots") if save_plots else None
    periods = periods or {}
    ids = [int(i) for i in source_ids]
    rv_applied = opts.get("rv_applied", 0.0)
    opts = {k: v for k, v in opts.items() if k != "rv_applied"}
    from .store import has_analysis, load_analysis
    summaries, tables, done = [], [], 0
    report = progress or (lambda msg, frac: None)
    t0 = time.time()

    def finish(sid, tab, summ):
        nonlocal done
        done += 1
        summaries.append(summ)
        tables.append(tab)
        report(f"{sid}: {summ['n_used']}/{summ['n_epochs']} epochs, RV = {summ['rv_mean']:.1f} ± {summ['rv_std']:.1f} km/s", done / len(ids))

    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    futures = {}
    try:
        for sid in ids:
            if cancel is not None and cancel.is_set():
                break
            if skip_existing and has_analysis(out, sid):
                old = load_analysis(out, sid)
                if old is not None:
                    tab = old.table
                    tab["source_id"] = np.full(len(tab), sid, dtype=np.int64)
                    done += 1
                    summaries.append(old.summary)
                    tables.append(tab)
                    report(f"{sid}: kept the results already saved", done / len(ids))
                    continue
            spectra = archive.spectra(sid, skip_contaminated=skip_contaminated, rv_applied=rv_applied)
            if not spectra:
                done += 1
                summaries.append(dict(source_id=sid, n_epochs=0, n_used=0))
                report(f"{sid}: no RVS epoch spectra", done / len(ids))
                continue
            args = (sid, spectra, periods.get(sid, np.nan), opts, plot_dir, str(out))
            if pool is None:
                finish(*_task(*args))
            else:
                futures[pool.submit(_task, *args)] = sid
        for fut in as_completed(futures):
            finish(*fut.result())
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    summary = Table(rows=[{k: s.get(k, np.nan) for k in dict.fromkeys(k for s in summaries for k in s)} for s in summaries]) if summaries else Table()
    epochs = vstack(tables) if tables else Table()
    summary.write(out / "rvs_summary.csv", format="ascii.csv", overwrite=True)
    if len(epochs):
        epochs.write(out / "rvs_epochs.csv", format="ascii.csv", overwrite=True)
    report(f"done in {time.time() - t0:.0f} s: {len(tables)} star(s) analysed, results in {out}", 1.0)
    return summary, epochs
