"""Synthetic hot-star RVS spectra, for tests and demonstrations."""

import numpy as np

from .lines import C_KMS, hot_star_lines
from .rv import _LineModel, _doppler  # noqa: F401  (the same line model as the fit)
from .spectrum import Spectrum

__all__ = ["simulate_spectrum"]


def simulate_spectrum(rv, snr=30.0, depths=None, sigma=60.0, gamma=60.0, wave_range=(8450.0, 8720.0), step=0.245,
                      time=np.nan, seed=None, name="synthetic", lines=None):
    """A continuum-normalised spectrum of the default hot-star lines at velocity ``rv`` (km/s), with white noise.

    ``depths`` maps a line group (``"paschen"``, ``"caii"``) to its peak depth (default 0.12 and 0.04), ``sigma``
    and ``gamma`` are the Gaussian and Lorentzian widths (km/s), ``snr`` the signal-to-noise ratio per pixel
    (inf: no noise). The default sampling is that of the RVS (0.245 Å).
    """
    rng = np.random.default_rng(seed)
    depths = {"paschen": 0.12, "caii": 0.04, **(depths or {})}
    model = _LineModel(lines or hot_star_lines(), True, None)
    w = np.arange(wave_range[0], wave_range[1], step)
    cols = model.columns(np.array([rv, sigma, gamma]), w)
    flux = 1.0 + cols @ np.array([depths[g] for g in model.labels])
    err = np.full_like(w, 0.0 if np.isinf(snr) else 1.0 / snr)
    noisy = flux + rng.normal(size=w.size) * err
    return Spectrum(w, noisy, np.where(err > 0, err, 1e-6), time, name)
