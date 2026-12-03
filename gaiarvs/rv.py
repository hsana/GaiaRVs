"""Radial velocities of hot stars from (Gaia RVS) spectra.

Hot stars (O to early F) have few and broad lines in the RVS window: the Paschen
series (P13 at 866.7 nm and the lines towards the series limit), the Ca II triplet
in A-F stars, and little else. Cross-correlation with a cool-star template fails
there, so this module fits a **line model with one common velocity**:

.. math::  F(\\lambda) = P(\\lambda) - \\sum_g a_g \\sum_{k\\in g} \\phi(\\lambda;\\ \\lambda_k D(v),\\ \\sigma, \\gamma)

with :math:`D(v)=\\sqrt{(1+v/c)/(1-v/c)}`, a low-order polynomial continuum
:math:`P`, one strength :math:`a_g` per line group (Paschen, Ca II; of either
sign, for emission), and a peak-normalised Voigt profile :math:`\\phi` whose
Gaussian (:math:`\\sigma`) and Lorentzian (:math:`\\gamma`) widths, in km/s, are
shared. The strengths and the continuum are linear and are eliminated (variable
projection), leaving :math:`(v, \\sigma, \\gamma)`, found by a grid search in
:math:`v` and then least squares. With a ``template`` (rest-frame wavelengths
in Å and normalised flux) the same machinery gives a maximum-likelihood
cross-correlation, with an optional extra Gaussian broadening.

The uncertainty is the least-squares one, scaled by the reduced chi-squared
when this exceeds 1 (or always, if the spectrum has no errors); ``n_boot``
adds a residual bootstrap. The result carries quality flags (``weak``: lines
hardly detected; ``flat``: the velocity profile varies by less than Δχ² = 25;
``ambiguous``: a second velocity within Δχ² < 9;
``edge``: at the limit of the search range; ``clipped``: pixels rejected).
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.special import wofz

from .lines import C_KMS, DIB_8620, hot_star_lines
from .spectrum import Spectrum

__all__ = ["RVResult", "measure_rv", "measure_many", "to_radial_velocity"]


def _doppler(v):
    b = np.asarray(v, dtype=float) / C_KMS
    return np.sqrt((1 + b) / (1 - b))


def _voigt_peak1(wave, centres, sig_v, gam_v):
    """Peak-normalised Voigt profiles, shape (len(wave), len(centres)); widths in km/s."""
    sig = np.maximum(centres * sig_v / C_KMS, 1e-6)
    gam = centres * gam_v / C_KMS
    s2 = sig * np.sqrt(2.0)
    return wofz((wave[:, None] - centres[None, :] + 1j * gam) / s2).real / wofz(1j * gam / s2).real


class _LineModel:
    """Voigt lines with common velocity and widths; one amplitude per group (or per line)."""
    names = ("v", "sigma", "gamma")
    lower = np.array([-np.inf, 8.0, 0.0])
    upper = np.array([np.inf, 800.0, 1500.0])
    scale = np.array([10.0, 20.0, 20.0])
    trials = ((30.0, 30.0), (100.0, 100.0), (250.0, 250.0))

    def __init__(self, lines, tie_groups, fix_widths):
        self.lines = list(lines)
        self.w0 = np.array([ln.wavelength for ln in self.lines])
        groups = sorted({ln.group for ln in self.lines}) if tie_groups else [ln.name for ln in self.lines]
        self.labels = groups
        key = (lambda ln: ln.group) if tie_groups else (lambda ln: ln.name)
        self.member = np.array([[key(ln) == g for g in groups] for ln in self.lines], dtype=float)  # (lines, groups)
        self.fixed = None if fix_widths is None else np.asarray(fix_widths, dtype=float)

    def theta(self, v, tail):
        return np.concatenate([[v], tail])

    def columns(self, theta, wave):
        v, sig, gam = theta
        phi = _voigt_peak1(wave, self.w0 * _doppler(v), sig, gam)
        return -(phi @ self.member)

    # widths that are free
    @property
    def free(self):
        return slice(0, 3) if self.fixed is None else slice(0, 1)


class _TemplateModel:
    """A rest-frame template, Doppler-shifted and optionally broadened by an extra Gaussian."""
    scale = np.array([10.0, 20.0])
    lower = np.array([-np.inf, 0.0])
    upper = np.array([np.inf, 500.0])
    trials = ((0.0,), (50.0,), (150.0,))
    step = 1.0  # km/s, sampling of the log-wavelength grid

    def __init__(self, wave, flux, broaden):
        wave, flux = np.asarray(wave, float), np.asarray(flux, float)
        o = np.argsort(wave)
        self.lnw = np.arange(np.log(wave[o][0]), np.log(wave[o][-1]), self.step / C_KMS)
        self.flux = np.interp(self.lnw, np.log(wave[o]), flux[o])
        self.names = ("v", "broadening") if broaden else ("v",)
        self.broaden = broaden
        self.labels = ["template"]
        self.fixed = None
        self.free = slice(0, 2 if broaden else 1)
        if not broaden:
            self.lower, self.upper, self.scale, self.trials = self.lower[:1], self.upper[:1], self.scale[:1], ((),)

    def theta(self, v, tail):
        return np.concatenate([[v], tail])

    def columns(self, theta, wave):
        t = self.flux
        if self.broaden and theta[1] > 0.05:
            t = gaussian_filter1d(t, theta[1] / self.step, mode="nearest")
        rest = np.log(wave / _doppler(theta[0]))
        return (np.interp(rest, self.lnw, t, left=1.0, right=1.0) - 1.0)[:, None]


@dataclass
class RVResult:
    """Outcome of :func:`measure_rv`. Velocities in km/s, in the frame of the input wavelengths.

    ``rv_total = rv + rv_applied`` adds the velocity already removed from the spectrum (e.g. a rest-frame shift).
    """
    rv: float
    err: float
    rv_applied: float
    params: dict
    amplitudes: dict
    chi2: float
    dof: int
    error_scale: float
    significance: float
    flags: list
    wave: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray
    model: np.ndarray
    continuum: np.ndarray
    used: np.ndarray
    grid_v: np.ndarray
    grid_chi2: np.ndarray
    name: str = ""
    time: float = np.nan
    err_bootstrap: float = np.nan
    meta: dict = field(default_factory=dict)

    @property
    def rv_total(self):
        """Velocity including the one already removed from the spectrum (km/s)."""
        return self.rv + self.rv_applied

    @property
    def reduced_chi2(self):
        """chi-squared per degree of freedom (1 for correct errors and model)."""
        return self.chi2 / max(self.dof, 1)

    def summary(self):
        """A few lines of text: velocity, error, fit quality, line widths and strengths, flags."""
        p = ", ".join(f"{k}={v:.3g}" for k, v in self.params.items() if k != "v")
        a = ", ".join(f"{k}={v:.3g}" for k, v in self.amplitudes.items())
        s = (f"{self.name or 'spectrum'}: RV = {self.rv_total:.2f} ± {self.err:.2f} km/s  "
             f"(chi2/dof = {self.reduced_chi2:.2f}, {self.significance:.1f} sigma)\n  {p}\n  amplitudes: {a}")
        return s + (f"\n  flags: {', '.join(self.flags)}" if self.flags else "")

    def as_row(self):
        """The result as a flat dict (a row of the table of :func:`measure_many`)."""
        row = dict(name=self.name, time=self.time, rv=self.rv_total, rv_err=self.err, chi2red=self.reduced_chi2,
                   significance=self.significance, flags=",".join(self.flags))
        row.update({k: v for k, v in self.params.items() if k != "v"})
        return row

    def plot(self, fig=None):
        """Spectrum, model and residuals, with the chi-squared profile in velocity; returns the figure.

        Draws on ``fig`` (a matplotlib ``Figure``, cleared first) or on a new one.
        """
        from matplotlib.figure import Figure
        fig = Figure(figsize=(11, 5.5)) if fig is None else fig
        fig.clear()
        axs = fig.subplots(2, 2, gridspec_kw=dict(height_ratios=[3, 1], width_ratios=[3, 1.2]), sharex="col")
        a, r, c = axs[0, 0], axs[1, 0], axs[0, 1]
        w = self.wave / 10
        a.plot(w, self.flux, color="0.6", lw=0.7, label="data")
        a.plot(w[self.used], self.flux[self.used], "k.", ms=2, label="fitted pixels")
        a.plot(w, self.model, "C3", lw=1.2, label=f"RV = {self.rv_total:.1f} ± {self.err:.1f} km/s")
        a.plot(w, self.continuum, "C0--", lw=0.8)
        a.set_ylabel("normalised flux")
        a.legend(loc="lower left", fontsize=8)
        if self.name:
            a.set_title(self.name, fontsize=9)
        r.plot(w, (self.flux - self.model), color="0.5", lw=0.6)
        r.axhline(0, color="C3", lw=0.8)
        r.set_xlabel("wavelength (nm)")
        r.set_ylabel("residual")
        c.plot(self.grid_v, self.grid_chi2 - np.nanmin(self.grid_chi2), "k-", lw=0.9)
        c.axvline(self.rv, color="C3")
        c.set_xlabel("velocity (km/s)")
        c.set_ylabel(r"$\Delta\chi^2$")
        if np.nanmax(self.grid_chi2 - np.nanmin(self.grid_chi2)) > 30:
            c.set_yscale("symlog", linthresh=10)
        c.set_ylim(bottom=0)
        c.tick_params(labelbottom=True)
        axs[1, 1].axis("off")
        fig.tight_layout()
        return fig


def _poly(x, order):
    xm, half = 0.5 * (x.max() + x.min()), 0.5 * np.ptp(x)
    return np.polynomial.legendre.legvander((x - xm) / half, order)


def measure_rv(spec, lines=None, template=None, vrange=(-500.0, 500.0), vstep=10.0, wave_range=None, mask=(),
               mask_dib=True, poly_order=1, tie_groups=True, fix_widths=None, broaden=True, scale_errors="inflate",
               clip=5.0, n_boot=0, seed=0, method="fit"):
    """Radial velocity of one spectrum (see the module documentation for the model).

    Parameters
    ----------
    spec : Spectrum
    lines : list of Line, optional
        Rest-frame lines (vacuum Å) to fit; default :func:`gaiarvs.lines.hot_star_lines`. Ignored with
        a ``template``.
    template : (wave, flux), optional
        Rest-frame template (Å, normalised flux). Gives a maximum-likelihood cross-correlation instead.
    vrange, vstep : (float, float), float
        Search range and grid step (km/s) of the first, global stage. The RVS resolution is about 26 km/s, so 10 is fine;
        lines at the edge of the spectrum make wide ranges ambiguous.
    wave_range : (float, float), optional
        Wavelengths (Å) to use; default: everything.
    mask : list of (lo, hi)
        Wavelength intervals (Å, in the frame of the data) to ignore.
    mask_dib : bool
        Ignore ±4 Å around the interstellar band at 862 nm (which is not at the velocity of the star).
    poly_order : int
        Order of the continuum polynomial (Legendre), fitted together with the lines.
    tie_groups : bool
        One strength per line group (default); otherwise one per line (needs a good signal-to-noise ratio).
    fix_widths : (sigma, gamma), optional
        Keep the Gaussian and Lorentzian widths (km/s) fixed; useful at low signal-to-noise ratio.
    broaden : bool
        With a template: fit an extra Gaussian broadening (km/s).
    scale_errors : {"inflate", "always", "none"}
        Multiply the formal errors by sqrt(chi2/dof): when this is above 1 (default), always, or never.
        A spectrum without errors is always scaled (its errors are then relative).
    clip : float or None
        Reject pixels deviating by more than this many sigma from the fit, and refit.
    n_boot : int
        Residual-bootstrap realisations for ``err_bootstrap`` (0: none).
    method : {"fit", "ccf"}
        ``"ccf"``: classic cross-correlation with the ``template`` (default: the default hot-star line template)
        and maximum-likelihood errors, see :mod:`gaiarvs.ccf`; only ``vrange``, ``wave_range``, ``mask``,
        ``mask_dib`` and ``poly_order`` apply, and the result's ``meta`` has the CCF and autocorrelation widths.
    """
    if method == "ccf":
        from .ccf import ccf_rv
        return ccf_rv(spec, template, vrange=vrange, wave_range=wave_range, mask=mask, mask_dib=mask_dib,
                      poly_order=poly_order)
    if method != "fit":
        raise ValueError("method must be 'fit' or 'ccf'")
    spec = spec if isinstance(spec, Spectrum) else Spectrum(*spec)
    w, f, e = spec.wave, spec.flux.copy(), spec.err
    ok = np.isfinite(w) & np.isfinite(f)
    if wave_range is not None:
        ok &= (w >= wave_range[0]) & (w <= wave_range[1])
    for lo, hi in mask:
        ok &= ~((w >= lo) & (w <= hi))
    if mask_dib:
        c0 = DIB_8620 * (1 - spec.rv_applied / C_KMS)
        ok &= np.abs(w - c0) > 4.0
    have_err = bool(np.all(np.isfinite(e[ok]) & (e[ok] > 0)))
    if not have_err:
        scale_errors = "always"
    if ok.sum() < 30:
        raise ValueError(f"only {ok.sum()} usable pixels")
    if template is not None:
        model = _TemplateModel(*template, broaden=broaden)
    else:
        v0, v1 = vrange
        lo, hi = w[ok].min() * (1 - 1e-3 - abs(v1) / C_KMS) - 5, w[ok].max() * (1 + 1e-3 + abs(v0) / C_KMS) + 5
        sel = [ln for ln in (lines or hot_star_lines()) if lo <= ln.wavelength <= hi]
        if not sel:
            raise ValueError("no line of the list falls in the wavelength range")
        model = _LineModel(sel, tie_groups, fix_widths)
    P_all = _poly(w[ok], poly_order)
    ok_idx = np.where(ok)[0]
    weights_all = 1.0 / e if have_err else np.ones_like(e)

    def solve(theta, rows):
        x = w[ok_idx[rows]]
        A = np.hstack([P_all[rows], model.columns(theta, x)])
        wt = weights_all[ok_idx[rows]]
        Aw, y = A * wt[:, None], f[ok_idx[rows]] * wt
        c = np.linalg.lstsq(Aw, y, rcond=None)[0]
        return c, y - Aw @ c

    rows = np.ones(ok.sum(), dtype=bool)
    # stage 1: global grid in v for a few starting widths
    grid_v = np.arange(vrange[0], vrange[1] + vstep, vstep)
    best = (np.inf, None)
    chi_grid = np.full(grid_v.size, np.inf)
    for tail in model.trials:
        tl = np.asarray(tail, dtype=float) if (template is not None or fix_widths is None) else np.zeros(0)
        for i, v in enumerate(grid_v):
            th = np.concatenate([[v], tl])
            _, r = solve(_expand(model, th), rows)
            c2 = r @ r
            chi_grid[i] = min(chi_grid[i], c2)
            if c2 < best[0]:
                best = (c2, th.copy())
    th0 = best[1]

    def fit(rows, th_start):
        lo_b, up_b = model.lower[:th_start.size].copy(), model.upper[:th_start.size].copy()
        lo_b[0], up_b[0] = vrange[0] - 5 * vstep, vrange[1] + 5 * vstep
        th_start = np.clip(th_start, lo_b + 1e-9, up_b - 1e-9)
        res = least_squares(lambda t: solve(_expand(model, t), rows)[1], th_start, bounds=(lo_b, up_b),
                            x_scale=model.scale[:th_start.size], diff_step=1e-2)
        return res, lo_b, up_b

    res, lo_b, up_b = fit(rows, th0)
    nclip = 0
    if clip:
        for _ in range(2):
            c_, r_ = solve(_expand(model, res.x), rows)
            s = np.std(r_)
            # residuals of every usable pixel (clipped ones included) for the coefficients of this fit
            A = np.hstack([P_all, model.columns(_expand(model, res.x), w[ok])])
            r = (f[ok] - A @ c_) * weights_all[ok]
            keep = rows & (np.abs(r) < clip * max(s, 1e-12))
            if keep.sum() == rows.sum() or keep.sum() < 30:
                break
            rows = keep
            res, lo_b, up_b = fit(rows, res.x)
        nclip = int(ok.sum() - rows.sum())
    th = res.x
    coef, r = solve(_expand(model, th), rows)
    chi2, n, npar = float(r @ r), int(rows.sum()), th.size + coef.size
    dof = max(n - npar, 1)
    rchi = chi2 / dof
    scale = {"none": 1.0, "inflate": max(1.0, np.sqrt(rchi)), "always": np.sqrt(rchi)}[scale_errors]
    # covariance of the nonlinear parameters, leaving out those sitting on a bound
    free = (th - lo_b > 1e-6 * model.scale[:th.size]) & (up_b - th > 1e-6 * model.scale[:th.size])
    free[0] = True
    J = res.jac[:, free]
    cov = np.linalg.pinv(J.T @ J) * scale ** 2
    err = float(np.sqrt(cov[0, 0]))

    # flat-continuum comparison and ambiguity of the velocity
    c0 = np.linalg.lstsq(P_all[rows] * weights_all[ok_idx[rows]][:, None], f[ok_idx[rows]] * weights_all[ok_idx[rows]], rcond=None)[0]
    r0 = f[ok_idx[rows]] * weights_all[ok_idx[rows]] - (P_all[rows] * weights_all[ok_idx[rows]][:, None]) @ c0
    dchi = (r0 @ r0 - chi2) / scale ** 2
    significance = float(np.sqrt(max(dchi, 0.0)))
    flags = []
    if significance < 5:
        flags.append("weak")
    # velocity profile at the final widths (for the ambiguity test and the plots); the search stage used trial widths
    chi_grid = np.array([float(np.sum(solve(_expand(model, np.concatenate([[v], th[1:]])), rows)[1] ** 2)) for v in grid_v])
    g = chi_grid / scale ** 2
    loc = [i for i in range(1, g.size - 1) if g[i] <= g[i - 1] and g[i] <= g[i + 1]]
    if any(abs(grid_v[i] - th[0]) > 100 and g[i] - chi2 / scale ** 2 < 9 for i in loc):
        flags.append("ambiguous")
    if np.ptp(g) < 25.0:
        flags.append("flat")  # no velocity is preferred over another by more than 5 sigma
    if min(th[0] - vrange[0], vrange[1] - th[0]) < vstep:
        flags.append("edge")
    if nclip:
        flags.append("clipped")

    # full-spectrum model for plotting
    Pfull = _poly(np.r_[w[ok].min(), w[ok].max(), w], poly_order)[2:]  # same scaling as the fit, on every pixel
    cols = model.columns(_expand(model, th), w)
    npoly = poly_order + 1
    cont = Pfull @ coef[:npoly]
    mod = cont + cols @ coef[npoly:]
    used = np.zeros(w.size, dtype=bool)
    used[ok_idx[rows]] = True
    names = model.names[:th.size]
    params = {k: float(v) for k, v in zip(names, th)}
    amps = {k: float(v) for k, v in zip(model.labels, coef[npoly:])}
    err_boot = np.nan
    if n_boot:
        rng = np.random.default_rng(seed)
        base = mod[ok_idx[rows]]
        resid = (f[ok_idx[rows]] - base)
        vs = []
        f_orig = f.copy()
        for _ in range(n_boot):
            f[ok_idx[rows]] = base + rng.choice(resid, resid.size)
            vs.append(fit(rows, th)[0].x[0])
        f[:] = f_orig
        err_boot = float(np.std(vs, ddof=1))
    return RVResult(rv=float(th[0]), err=err, rv_applied=spec.rv_applied, params=params, amplitudes=amps, chi2=chi2,
                    dof=dof, error_scale=float(scale), significance=significance, flags=flags, wave=w.copy(), flux=f.copy(),
                    flux_err=e.copy(), model=mod, continuum=cont, used=used, grid_v=grid_v, grid_chi2=g,
                    name=spec.name, time=spec.time, err_bootstrap=err_boot)


def _expand(model, th):
    """Nonlinear parameters in the layout of ``model.columns`` (widths fixed by the user are filled in)."""
    if isinstance(model, _LineModel) and model.fixed is not None:
        return np.concatenate([th[:1], model.fixed])
    return th


def measure_many(spectra, **kw):
    """Measure a list of spectra (e.g. the epochs of one star); returns an astropy Table, one row per spectrum.

    Keyword arguments go to :func:`measure_rv`. A spectrum that fails gets a row with NaN and the error as flag.
    """
    from astropy.table import Table
    rows, results = [], []
    for s in spectra:
        try:
            r = measure_rv(s, **kw)
            rows.append(r.as_row())
            results.append(r)
        except Exception as ex:  # one bad spectrum must not stop a batch
            rows.append(dict(name=s.name, time=s.time, rv=np.nan, rv_err=np.nan, chi2red=np.nan, significance=np.nan,
                             flags=f"failed: {ex}"))
            results.append(None)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    tab = Table(rows=[{k: r.get(k, np.nan) for k in keys} for r in rows])
    tab.meta["results"] = results
    return tab


def to_radial_velocity(table, instrument="GaiaRVS", orbit="AB", max_flags=("weak", "flat", "ambiguous", "edge", "noisy"), **kw):
    """Turn the table of :func:`measure_many` into a ``combofit.RadialVelocity`` data set (needs the optional ``combofit`` package).

    Spectra whose flags include any of ``max_flags``, or without epoch or velocity, are left out. Extra
    keyword arguments (``jitter``, ``noise``, time-scale options, ...) go to the data set.
    """
    try:
        from combofit import RadialVelocity
    except ImportError as ex:
        raise ImportError("to_radial_velocity needs combofit: pip install combofit") from ex
    keep = np.array([np.isfinite(r["rv"]) and np.isfinite(r["time"]) and not any(f in str(r["flags"]) for f in max_flags)
                     for r in table])
    if not keep.any():
        raise ValueError("no spectrum with a usable velocity and epoch")
    t = table[keep]
    return RadialVelocity(np.asarray(t["time"], float), np.asarray(t["rv"], float), np.asarray(t["rv_err"], float),
                          instrument=instrument, orbit=orbit, **kw)
