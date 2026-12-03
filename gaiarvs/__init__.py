"""GaiaRVs: radial velocities of hot stars from Gaia RVS (and other) spectra."""

from ._version import __version__
from .lines import Line, air_to_vacuum, hydrogen_wavelength, paschen_lines, ca2_triplet, hot_star_lines
from .spectrum import Spectrum, read_spectrum, read_epoch_spectra
from .rv import RVResult, measure_rv, measure_many, to_radial_velocity
from .ccf import ccf_rv, default_template
from .synth import simulate_spectrum
from .dr4 import RvsArchive, read_targets
from .star import StarAnalysis, analyse_star, run_batch
