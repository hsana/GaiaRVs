"""A one-dimensional spectrum with uncertainties, and readers for Gaia RVS tables."""

import warnings
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Spectrum", "read_spectrum", "read_epoch_spectra"]

_WAVE = ("wavelength", "lambda", "wave", "wl", "lam")
_FLUX = ("flux", "normalised_flux", "normalized_flux", "flux_norm")
_ERR = ("flux_error", "flux_err", "error", "err", "sigma", "uncertainty")
_TO_ANGSTROM = {"angstrom": 1.0, "a": 1.0, "nm": 10.0, "um": 1e4, "micron": 1e4}


def _find(tab, names, what, required=True):
    low = {c.lower(): c for c in tab.colnames}
    for n in names:
        if n in low:
            return low[n]
    if required:
        raise KeyError(f"no {what} column among {tab.colnames}; pass its name explicitly")
    return None


@dataclass
class Spectrum:
    """A continuum-normalised spectrum.

    Parameters
    ----------
    wave : array_like
        Wavelengths in Å, in the frame of the data.
    flux : array_like
        Flux, normalised to a continuum near 1 (a low-order continuum is fitted anyway).
    err : array_like, optional
        1-sigma uncertainties of ``flux``. Without them, the fit assumes equal errors and scales them from
        the residuals.
    time : float, optional
        Epoch (e.g. BJD) of the spectrum, kept for the table of velocities.
    name : str
        Label.
    rv_applied : float
        Radial velocity (km/s) that was already removed from the wavelengths, if any (the spectrum was shifted to
        the rest frame with this velocity). The measured velocity is then relative to it; the result gives
        ``rv_total = rv + rv_applied``.
    """
    wave: np.ndarray
    flux: np.ndarray
    err: np.ndarray = None
    time: float = np.nan
    name: str = ""
    rv_applied: float = 0.0
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.wave = np.asarray(self.wave, dtype=float)
        self.flux = np.asarray(self.flux, dtype=float)
        if self.err is None:
            self.err = np.full_like(self.flux, np.nan)
        self.err = np.broadcast_to(np.asarray(self.err, dtype=float), self.flux.shape).copy()
        if not (self.wave.shape == self.flux.shape == self.err.shape) or self.wave.ndim != 1:
            raise ValueError("wave, flux and err must be one-dimensional arrays of the same length")
        order = np.argsort(self.wave)
        self.wave, self.flux, self.err = self.wave[order], self.flux[order], self.err[order]

    def __len__(self):
        return self.wave.size

    @property
    def has_errors(self):
        """True when every pixel has a finite, positive uncertainty."""
        return bool(np.all(np.isfinite(self.err) & (self.err > 0)))

    def normalised(self, order=2, nsigma=(1.5, 4.0), niter=5):
        """Return a copy divided by a polynomial fitted to the upper envelope (pseudo-continuum), for raw spectra."""
        x = (self.wave - self.wave.mean()) / np.ptp(self.wave) * 2
        good = np.isfinite(self.flux)
        for _ in range(niter):
            c = np.polyfit(x[good], self.flux[good], order)
            r = self.flux - np.polyval(c, x)
            s = 1.4826 * np.nanmedian(np.abs(r[good]))
            good = np.isfinite(r) & (r > -nsigma[0] * s) & (r < nsigma[1] * s)
        cont = np.polyval(c, x)
        return Spectrum(self.wave, self.flux / cont, self.err / cont, self.time, self.name, self.rv_applied, dict(self.meta))


def read_spectrum(path, wave=None, flux=None, err=None, unit=None, time=np.nan, rv_applied=0.0, name=None, **table_kw):
    """Read a spectrum from a table (CSV, ECSV, FITS, VOTable, ...), e.g. a Gaia DR3 RVS spectrum from DataLink.

    Columns are found by name (``wavelength``, ``flux``, ``flux_error`` and common variants) unless given. The
    wavelength unit is read from the column when it has one; otherwise ``unit`` (``"nm"``, ``"Angstrom"``, ...)
    or, if absent, a guess: wavelengths below 1000 are taken as nm (the Gaia unit).
    """
    from astropy.table import Table
    path = str(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab = Table.read(path, **table_kw)
    cw, cf, ce = wave or _find(tab, _WAVE, "wavelength"), flux or _find(tab, _FLUX, "flux"), err or _find(tab, _ERR, "flux error", False)
    w = np.asarray(tab[cw], dtype=float)
    u = unit or (str(tab[cw].unit) if getattr(tab[cw], "unit", None) is not None else None)
    scale = _TO_ANGSTROM.get(str(u).lower(), None) if u else None
    if scale is None:
        scale = 10.0 if np.nanmedian(w) < 1000 else 1.0
    from pathlib import Path
    return Spectrum(w * scale, np.asarray(tab[cf], dtype=float), None if ce is None else np.asarray(tab[ce], dtype=float),
                    time, name or Path(path).stem, rv_applied)


def read_epoch_spectra(path, wave="wavelength", flux="flux", err="flux_error", time="time", unit="nm", name=None, **table_kw):
    """Read a table with one row per epoch and array-valued columns (wavelength, flux, error), e.g. Gaia DR4 epoch RVS spectra.

    Returns a list of :class:`Spectrum`. This follows the layout of the Gaia archive's epoch products but
    has only been exercised on synthetic tables: check the column names against your file.
    """
    from astropy.table import Table
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab = Table.read(str(path), **table_kw)
    scale = _TO_ANGSTROM[unit.lower()]
    out = []
    for i, row in enumerate(tab):
        t = float(row[time]) if time in tab.colnames else np.nan
        e = np.asarray(row[err], dtype=float) if err in tab.colnames else None
        out.append(Spectrum(np.asarray(row[wave], dtype=float) * scale, np.asarray(row[flux], dtype=float), e, t,
                            f"{name or 'epoch'}_{i}"))
    return out
