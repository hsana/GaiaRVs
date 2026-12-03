"""Velocities of OB stars from normalised HERMES spectra (air wavelengths, barycentric correction already applied),
with the same line-fit machinery as for the RVS spectra, on helium, metal (Mg, Si, C, N, O) lines; hydrogen, the
interstellar bands and the sodium D lines are masked."""

import time
from pathlib import Path

import numpy as np
from astropy.io import fits

from gaiarvs import Line, Spectrum, measure_rv

C = 299792.458
BASE_DIR = Path("/STER/GaiaBH/archive/spectra/HERMES_spectra")
# air wavelengths (A), as in HERMES Xplorer (lines.py): group, name, wavelength
_LINES = [
    ("He I", "He I 4026", 4026.19), ("He I", "He I 4388", 4387.93), ("He I", "He I 4471", 4471.48), ("He I", "He I 4713", 4713.15),
    ("He I", "He I 4922", 4921.93), ("He I", "He I 5876", 5875.62), ("He I", "He I 6678", 6678.15),
    ("He II", "He II 4200", 4199.83), ("He II", "He II 4541", 4541.59), ("He II", "He II 4686", 4685.68), ("He II", "He II 5412", 5411.52),
    ("C", "C II 4267", 4267.26), ("C", "C III 5696", 5695.92),
    ("N", "N III 4097", 4097.31), ("N", "N III 4634", 4634.14), ("N", "N II 5680", 5679.56),
    ("O", "O II 4349", 4349.43), ("O", "O II 4415", 4414.90), ("O", "O II 4662", 4661.63), ("O", "O III 5592", 5592.25),
    ("Mg", "Mg II 4481", 4481.13),
    ("Si", "Si III 4553", 4552.62), ("Si", "Si III 4568", 4567.84), ("Si", "Si IV 4089", 4088.86), ("Si", "Si IV 4116", 4116.10),
]
LINES = [Line(n, w, g) for g, n, w in _LINES]
# regions to ignore (air wavelengths, A): Balmer lines, interstellar bands, sodium D, telluric
MASK = [(4101.7 - 28, 4101.7 + 28), (4340.5 - 32, 4340.5 + 32), (4861.3 - 42, 4861.3 + 42), (6562.8 - 60, 6562.8 + 60),
        (4428.0 - 8, 4428.0 + 8), (4726.9 - 4, 4726.9 + 4), (4762.7 - 4, 4762.7 + 4), (5780.5 - 4, 5780.5 + 4), (5797.1 - 3, 5797.1 + 3),
        (5889.9 - 4, 5895.9 + 4), (6195.97 - 3, 6195.97 + 3), (6283.8 - 9, 6283.8 + 9), (6613.6 - 4, 6613.6 + 4)]
WAVE_RANGE = (4000.0, 6700.0)


def read_hermes(path, rebin=4):
    """Normalised HERMES spectrum as a :class:`gaiarvs.Spectrum` (air wavelengths, rebinned by ``rebin`` pixels); time = BJD."""
    with fits.open(path) as h:
        flux = np.asarray(h[0].data, dtype=float)
        hd = h[0].header
    crpix = hd.get("CRPIX1", 1.0)
    wave = np.exp(hd["CRVAL1"] + hd["CDELT1"] * (np.arange(flux.size) + 1 - crpix))
    ok = (wave >= WAVE_RANGE[0] - 5) & (wave <= WAVE_RANGE[1] + 5)
    wave, flux = wave[ok], flux[ok]
    n = (wave.size // rebin) * rebin
    wave = wave[:n].reshape(-1, rebin).mean(axis=1)
    flux = flux[:n].reshape(-1, rebin).mean(axis=1)
    return Spectrum(wave, flux, None, float(hd["BJD"]), Path(path).name.split("_")[0], 0.0,
                    dict(object=hd.get("OBJECT"), bvcor=hd.get("BVCOR"), date=hd.get("DATE-AVG")))


def measure(spec, vrange=(-350.0, 350.0), **kw):
    """Velocity of a HERMES spectrum with the helium and metal lines (km/s, barycentric)."""
    return measure_rv(spec, lines=LINES, vrange=vrange, vstep=10.0, wave_range=WAVE_RANGE, mask=MASK, mask_dib=False,
                      poly_order=2, tie_groups=True, **kw)


def hermes_files(folder):
    """The normalised spectra of a folder (retries a few times: /STER is automounted and can be briefly unavailable)."""
    folder = Path(folder)
    for _ in range(6):
        files = sorted((folder / "normalised").glob("*_norm.fits"))
        if files:
            return files
        time.sleep(2)
    return []
