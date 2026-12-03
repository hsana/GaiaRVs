"""Spectral lines of hot stars in the Gaia RVS window (845-872 nm).

Wavelengths are **vacuum** wavelengths in Å. The hydrogen lines are computed
from the Rydberg formula (with the reduced-mass Rydberg constant of
hydrogen), the others are converted from the standard air wavelengths.
"""

from dataclasses import dataclass

import numpy as np

__all__ = ["C_KMS", "Line", "air_to_vacuum", "hydrogen_wavelength", "paschen_lines", "ca2_triplet",
           "hot_star_lines", "DIB_8620"]

C_KMS = 299792.458
_RYDBERG_H = 10967758.34  # m^-1, hydrogen (reduced-mass) value


def air_to_vacuum(wave_air):
    """Vacuum wavelength (Å) from the air wavelength (Å): Ciddor/IAU formula as used by VALD."""
    s2 = (1e4 / np.asarray(wave_air, dtype=float)) ** 2
    n = 1 + 8.336624212083e-5 + 2.408926869968e-2 / (130.1065924522 - s2) + 1.599740894897e-4 / (38.92568793293 - s2)
    return np.asarray(wave_air, dtype=float) * n


def hydrogen_wavelength(n_low, n_up):
    """Vacuum wavelength (Å) of the hydrogen transition ``n_up`` -> ``n_low`` (Paschen: ``n_low = 3``)."""
    return 1e10 / (_RYDBERG_H * (1.0 / n_low ** 2 - 1.0 / np.asarray(n_up, dtype=float) ** 2))


@dataclass(frozen=True)
class Line:
    """A spectral line: a label, the vacuum rest wavelength (Å) and the group sharing one strength."""
    name: str
    wavelength: float
    group: str = "other"


def paschen_lines(n_min=11, n_max=24):
    """Paschen lines Pn (n = n_min..n_max): P11 is at 886 nm, P13 at 867 nm, the series limit at 820 nm."""
    return [Line(f"P{n}", float(hydrogen_wavelength(3, n)), "paschen") for n in range(n_min, n_max + 1)]


def ca2_triplet():
    """The Ca II triplet (air wavelengths 849.80, 854.21, 866.21 nm), blended with P16 and P13 in hot stars."""
    return [Line(f"CaII{int(w)}", float(air_to_vacuum(w)), "caii") for w in (8498.02, 8542.09, 8662.14)]


def hot_star_lines():
    """Default line list for B-A-F stars: the Paschen series and the Ca II triplet (the latter free in sign and strength)."""
    return paschen_lines() + ca2_triplet()


#: The interstellar band at 862 nm (air wavelength 8620.4 Å), observed at the velocity of the gas, not of the star.
DIB_8620 = float(air_to_vacuum(8620.4))
