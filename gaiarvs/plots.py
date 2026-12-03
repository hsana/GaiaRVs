"""Diagnostic figures of a :class:`gaiarvs.star.StarAnalysis` (matplotlib ``Figure`` objects, no pyplot needed)."""

import warnings
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .lines import C_KMS, hydrogen_wavelength

__all__ = ["rv_curve_figure", "epoch_figure", "dynamic_spectrum_figure", "save_star_plots"]

_COLOURS = {"ok": "C0", "bad": "C1", "failed": "0.6"}


def rv_curve_figure(an, fig=None, selected=None):
    """Velocity against time and, if the star has a period, against phase. Returns ``(fig, artists)`` where
    ``artists`` are the scatter collections (their point index is the epoch index, for picking)."""
    fig = Figure(figsize=(11, 4.8)) if fig is None else fig
    fig.clear()
    t = np.asarray(an.table["time"], float)
    rv = np.asarray(an.table["rv"], float)
    e = np.asarray(an.table["rv_err"], float)
    used = an.used
    has_p = np.isfinite(an.period) and an.period > 0 and len(t) > 1
    axs = np.atleast_1d(fig.subplots(1, 2 if has_p else 1, gridspec_kw=dict(width_ratios=[2, 1]) if has_p else None))
    artists = []
    x0 = np.floor(np.nanmin(t)) if len(t) else 0.0
    panels = [(axs[0], t - x0, f"BJD(TDB) - {x0:.0f}")]
    if has_p:
        panels.append((axs[1], ((t - np.nanmin(t)) / an.period) % 1.0, f"phase (P = {an.period:.3f} d, from the first epoch)"))
    for ax, x, label in panels:
        ax.errorbar(x[used], rv[used], e[used], fmt="none", ecolor="0.7", lw=0.8, zorder=1)
        art = ax.scatter(x, rv, c=np.where(used, _COLOURS["ok"], _COLOURS["bad"]), s=22, zorder=2, picker=True, pickradius=6)
        artists.append(art)
        ax.set_xlabel(label)
        ax.set_ylabel("RV (km/s)")
        if selected is not None and 0 <= selected < len(x) and np.isfinite(rv[selected]):
            ax.plot(x[selected], rv[selected], "o", mfc="none", mec="C3", ms=12, mew=1.5, zorder=3)
        if np.isfinite(an.summary.get("rv_mean", np.nan)):
            ax.axhline(an.summary["rv_mean"], color="0.5", lw=0.7, ls="--")
    s = an.summary
    fig.suptitle(f"Gaia DR4 {an.source_id}: {s.get('n_used', 0)}/{s.get('n_epochs', 0)} epochs, mean RV "
                 f"{s.get('rv_mean', np.nan):.1f} ± {s.get('rv_mean_err', np.nan):.1f} km/s, scatter {s.get('rv_std', np.nan):.1f} "
                 f"(median error {s.get('median_err', np.nan):.1f}), chi2/dof = {s.get('chi2_const', np.nan):.0f}/{s.get('dof', 0)}",
                 fontsize=9)
    fig.tight_layout()
    return fig, artists


def epoch_figure(an, i, fig=None):
    """The fit of epoch ``i`` (spectrum, model, residuals, velocity profile)."""
    fig = Figure(figsize=(11, 5.5)) if fig is None else fig
    r = an.results[i] if 0 <= i < len(an.results) else None
    if r is None:
        fig.clear()
        fig.text(0.5, 0.5, "this epoch could not be measured", ha="center")
        return fig
    return r.plot(fig)


def dynamic_spectrum_figure(an, fig=None):
    """Epochs (time order, bottom to top) against wavelength, with the Paschen lines at each epoch's velocity; and the velocities."""
    fig = Figure(figsize=(11, 6)) if fig is None else fig
    fig.clear()
    n = len(an.spectra)
    if n == 0:
        return fig
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 4], width_ratios=[4, 1], hspace=0.05, wspace=0.05)
    ax0, ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0], sharex=None), fig.add_subplot(gs[1, 1], sharey=None)
    w = an.spectra[0].wave / 10
    flux = np.array([s.flux if len(s.flux) == len(w) else np.full(len(w), np.nan) for s in an.spectra])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # the first pixels are blank in every epoch
        ax0.plot(w, np.nanmedian(flux, axis=0), "k", lw=0.8)
    ax0.set_ylabel("median")
    ax0.tick_params(labelbottom=False)
    vmin, vmax = np.nanpercentile(flux, [2, 99]) if np.isfinite(flux).any() else (0, 1)
    ax1.imshow(flux, origin="lower", aspect="auto", extent=[w[0], w[-1], -0.5, n - 0.5], cmap="viridis", vmin=vmin, vmax=vmax,
               interpolation="nearest")
    rv = np.asarray(an.table["rv"], float)
    lam = [float(hydrogen_wavelength(3, k)) / 10 for k in (13, 14, 15, 16, 17)]
    for l in lam:
        if w[0] - 2 < l < w[-1] + 2:
            ax1.plot(l * (1 + rv / C_KMS), np.arange(n), "w-", lw=0.7, alpha=0.8)
    ax1.set_xlim(w[0], w[-1])
    ax0.set_xlim(w[0], w[-1])
    ax1.set_xlabel("wavelength (nm)  [white: Paschen lines at the measured velocities]")
    ax1.set_ylabel("epoch (time order)")
    used = an.used
    ax2.errorbar(rv[used], np.arange(n)[used], xerr=np.asarray(an.table["rv_err"], float)[used], fmt="o", ms=3, color="C0", lw=0.8)
    if (~used).any():
        ax2.plot(rv[~used], np.arange(n)[~used], "o", ms=3, color="C1")
    ax2.set_ylim(-0.5, n - 0.5)
    ax2.set_xlabel("RV (km/s)")
    ax2.tick_params(labelleft=False)
    fig.suptitle(f"Gaia DR4 {an.source_id}: RVS epoch spectra", fontsize=9)
    return fig


def save_star_plots(an, folder, dpi=110):
    """Write ``<source_id>_rv.png`` and ``<source_id>_dynamic.png`` (and the fit of the middle epoch) into ``folder``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    f, _ = rv_curve_figure(an)
    f.savefig(folder / f"{an.source_id}_rv.png", dpi=dpi)
    dynamic_spectrum_figure(an).savefig(folder / f"{an.source_id}_dynamic.png", dpi=dpi)
    if an.results:
        epoch_figure(an, len(an.results) // 2).savefig(folder / f"{an.source_id}_epoch_fit.png", dpi=dpi)
