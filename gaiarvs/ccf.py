"""Classic cross-correlation radial velocity (Tonry & Davis style, maximum-likelihood errors).

The normalised cross-correlation :math:`C(v)=\\sum w f t_v/\\sqrt{\\sum w t_v^2\\,\\sum w f^2}` of the
continuum-subtracted spectrum :math:`f` with the template :math:`t` shifted by :math:`v` is evaluated on a grid and
refined around its maximum with a parabola. The error is the maximum-likelihood one: the curvature of
:math:`\\chi^2(v)`, minimised over the template strength, at the maximum (Δχ² = 1), scaled by
√(χ²/dof) when that exceeds 1 (always, if the spectrum has no errors). Zucker's (2003) formula, which
needs the effective number of pixels, calibrated badly on RVS-like data and is not used. The **autocorrelation of the template** gives the width a perfect match
would have: ``meta["ccf_width_ratio"]`` (FWHM of the CCF over that of the autocorrelation) well above 1 signals
a template that is too narrow, rotation not in the template, or blended lines (a binary).
"""

import numpy as np

from .lines import C_KMS, DIB_8620, hot_star_lines
from .rv import RVResult, _doppler, _LineModel
from .spectrum import Spectrum

__all__ = ["ccf_rv", "default_template"]

_RES_FWHM_KMS = 26.0  # RVS resolution element, sets the number of independent pixels


def default_template(sigma=60.0, gamma=60.0, depths=(0.12, 0.04), wave_range=(8200.0, 9000.0)):
    """Rest-frame template of the default Paschen / Ca II lines (depth of each group, widths in km/s); returns (wave, flux)."""
    m = _LineModel(hot_star_lines(), True, None)
    w = np.arange(*wave_range, 0.05)
    amp = {"paschen": depths[0], "caii": depths[1]}
    return w, 1.0 + m.columns(np.array([0.0, sigma, gamma]), w) @ np.array([amp[g] for g in m.labels])


def _fwhm(lag, c):
    """FWHM (km/s) of the main peak of c(lag) (c normalised to its maximum), by linear interpolation."""
    i = int(np.argmax(c))
    half = c[i] / 2
    lo, hi = i, i
    while lo > 0 and c[lo] > half:
        lo -= 1
    while hi < c.size - 1 and c[hi] > half:
        hi += 1
    xl = lag[lo] + (half - c[lo]) / (c[lo + 1] - c[lo]) * (lag[lo + 1] - lag[lo]) if c[lo + 1] != c[lo] else lag[lo]
    xh = lag[hi - 1] + (half - c[hi - 1]) / (c[hi] - c[hi - 1]) * (lag[hi] - lag[hi - 1]) if c[hi] != c[hi - 1] else lag[hi]
    return float(xh - xl)


def ccf_rv(spec, template=None, vrange=(-500.0, 500.0), vstep=5.0, wave_range=None, mask=(), mask_dib=True, poly_order=1):
    """Radial velocity by cross-correlation with a rest-frame ``template`` = (wave Å, normalised flux).

    Without a template, :func:`default_template` is used (its line balance and widths are assumptions: with a
    different star, supply a template). Other arguments as in :func:`gaiarvs.rv.measure_rv`.
    Returns an :class:`RVResult` whose ``model`` is the scaled template at the best velocity and whose
    ``grid_chi2`` is :math:`-2 N_{\\rm eff}\\ln(1-C^2)/2`-like Δχ² (monotonic in C), for plotting.
    """
    from .rv import _poly
    spec = spec if isinstance(spec, Spectrum) else Spectrum(*spec)
    tw, tf = template if template is not None else default_template()
    w, f = spec.wave, spec.flux
    ok = np.isfinite(w) & np.isfinite(f)
    if wave_range is not None:
        ok &= (w >= wave_range[0]) & (w <= wave_range[1])
    for lo, hi in mask:
        ok &= ~((w >= lo) & (w <= hi))
    if mask_dib:
        ok &= np.abs(w - DIB_8620 * (1 - spec.rv_applied / C_KMS)) > 4.0
    if ok.sum() < 30:
        raise ValueError(f"only {ok.sum()} usable pixels")
    idx = np.where(ok)[0]
    P = _poly(w[ok], poly_order)
    # remove the continuum with a polynomial fitted to the pixels (lines are shallow and broad: iterate once, clipping lines)
    keep = np.ones(idx.size, bool)
    for _ in range(3):
        c = np.linalg.lstsq(P[keep], f[ok][keep], rcond=None)[0]
        r = f[ok] - P @ c
        keep = r > -1.5 * np.std(r[keep])
    fp = f[ok] - P @ c
    x = w[ok]
    t0 = np.asarray(tf, float) - 1.0
    lnw = np.log(np.asarray(tw, float))

    def tmpl_at(v):
        return np.interp(np.log(x / _doppler(v)), lnw, t0, left=0.0, right=0.0)

    def corr(v):
        t = tmpl_at(v)
        den = np.sqrt((t @ t) * (fp @ fp))
        return (fp @ t) / den if den > 0 else 0.0

    grid = np.arange(vrange[0], vrange[1] + vstep, vstep)
    cc = np.array([corr(v) for v in grid])
    i = int(np.argmax(cc))
    # refine: parabola through the points within the half-maximum of the peak, on a fine grid
    fine = np.arange(grid[max(i - 3, 0)], grid[min(i + 3, grid.size - 1)] + 0.5, 0.5)
    cf = np.array([corr(v) for v in fine])
    j = int(np.argmax(cf))
    sel = cf > cf[j] - 0.5 * (cf[j] - np.median(cc)) * 0.5
    sel = sel if sel.sum() >= 5 else np.abs(fine - fine[j]) <= 4
    a, b, c0 = np.polyfit(fine[sel] - fine[j], cf[sel], 2)
    dv = -b / (2 * a) if a < 0 else 0.0
    v_best, cmax = float(fine[j] + dv), float(c0 + b * dv + a * dv * dv)
    # error: curvature of chi2(v) = min over the template scale of sum(((f - s t_v)/sigma)^2) at the peak (Delta chi2 = 1)
    span = np.ptp(x) * C_KMS / np.mean(x)
    n_eff = max(span / _RES_FWHM_KMS, 3.0)
    e = spec.err[ok]
    have_err = bool(np.all(np.isfinite(e) & (e > 0)))
    wt2 = 1.0 / e ** 2 if have_err else np.ones_like(fp)

    def chi2_at(v):
        t = tmpl_at(v)
        s = (wt2 * fp * t).sum() / max((wt2 * t * t).sum(), 1e-300)
        return (wt2 * (fp - s * t) ** 2).sum()

    h = np.linspace(-15.0, 15.0, 13)
    q = np.array([chi2_at(v_best + d) for d in h])
    qa, qb, qc = np.polyfit(h, q, 2)
    chi_min = qc - qb ** 2 / (4 * qa) if qa > 0 else np.nan
    dof = max(fp.size - 3 - poly_order, 1)
    scale = np.sqrt(chi_min / dof) if not have_err else max(1.0, np.sqrt(chi_min / dof))
    err = float(scale / np.sqrt(qa)) if qa > 0 else np.nan

    # widths: CCF against the template's own autocorrelation
    lag = np.arange(-400.0, 400.0 + 1.0, 2.0)
    xs = np.linspace(x.min(), x.max(), x.size)
    def auto(l):
        a1 = np.interp(np.log(xs), lnw, t0, left=0.0, right=0.0)
        a2 = np.interp(np.log(xs / _doppler(l)), lnw, t0, left=0.0, right=0.0)
        return a1 @ a2 / np.sqrt((a1 @ a1) * (a2 @ a2))
    ac = np.array([auto(l) for l in lag])
    ccl = np.array([corr(v_best + l) for l in lag])
    w_ccf, w_auto = _fwhm(lag, ccl / max(ccl.max(), 1e-12)), _fwhm(lag, ac / ac.max())
    ratio = w_ccf / w_auto if w_auto > 0 else np.nan

    t = tmpl_at(v_best)
    tscale = (fp @ t) / (t @ t) if t @ t > 0 else 0.0
    cont = _poly(np.r_[x.min(), x.max(), w], poly_order)[2:] @ c
    model = cont + tscale * np.interp(np.log(w / _doppler(v_best)), lnw, t0, left=0.0, right=0.0)
    flags = []
    if cmax < 0.2:
        flags.append("weak")
    others = [grid[k] for k in range(1, grid.size - 1) if cc[k] >= cc[k - 1] and cc[k] >= cc[k + 1] and abs(grid[k] - v_best) > 100 and cc[k] > 0.8 * cmax]
    if others:
        flags.append("ambiguous")
    if min(v_best - vrange[0], vrange[1] - v_best) < vstep:
        flags.append("edge")
    if np.isfinite(ratio) and ratio > 1.5:
        flags.append("broad")
    used = np.zeros(w.size, bool)
    used[idx] = True
    chi = -n_eff * np.log(np.clip(1 - cc ** 2, 1e-12, None))
    return RVResult(rv=v_best, err=err, rv_applied=spec.rv_applied, params={"v": v_best, "ccf_peak": cmax},
                    amplitudes={"template": float(tscale)}, chi2=float("nan"), dof=int(ok.sum()), error_scale=float(scale),
                    significance=float(cmax * np.sqrt(n_eff)), flags=flags, wave=w.copy(), flux=f.copy(), flux_err=spec.err.copy(),
                    model=model, continuum=cont, used=used, grid_v=grid, grid_chi2=-chi, name=spec.name, time=spec.time,
                    meta=dict(ccf_peak=cmax, ccf_fwhm=w_ccf, autocorr_fwhm=w_auto, ccf_width_ratio=ratio, n_eff=n_eff))
