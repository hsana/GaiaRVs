import numpy as np
import pytest
from astropy.table import Table

import gaiarvs
from gaiarvs import (Spectrum, hot_star_lines, hydrogen_wavelength, air_to_vacuum, measure_many, measure_rv,
                              read_spectrum, simulate_spectrum, to_radial_velocity)


def test_line_wavelengths():
    # Paschen-13 in air is 8665.02 A; Ca II 8662.14 in air
    assert abs(float(hydrogen_wavelength(3, 13)) - 8667.4) < 0.1
    assert abs(float(air_to_vacuum(8662.14)) - 8664.52) < 0.02


@pytest.mark.parametrize("v", [-310.0, -20.0, 0.0, 95.0, 410.0])
def test_recovers_velocity(v):
    r = measure_rv(simulate_spectrum(v, snr=60, seed=3))
    assert abs(r.rv - v) < 4 * r.err and r.err < 4
    assert not r.flags


def test_errors_are_calibrated():
    pulls = []
    for k in range(40):
        v = np.random.default_rng(k).uniform(-250, 250)
        r = measure_rv(simulate_spectrum(v, snr=15, seed=500 + k))
        pulls.append((r.rv - v) / r.err)
    assert abs(np.mean(pulls)) < 0.4 and 0.7 < np.std(pulls) < 1.4


def test_unmodelled_profile_template_and_errors_absent():
    # a template of other line shape (Gaussian, not Voigt) but the right line balance: no bias
    w = np.arange(8300, 8900, 0.1)
    t = np.ones_like(w)
    for ln in hot_star_lines():
        t -= (0.12 if ln.group == 'paschen' else 0.04) * np.exp(-0.5 * ((w - ln.wavelength) / (ln.wavelength * 80 / 299792.458)) ** 2)
    s = simulate_spectrum(75.0, snr=40, seed=5)
    r = measure_rv(s, template=(w, t))
    assert abs(r.rv - 75.0) < 6 * r.err and r.err < 10
    s2 = Spectrum(s.wave, s.flux)          # no errors given: scaled from the residuals
    r2 = measure_rv(s2)
    assert abs(r2.rv - 75.0) < 6 * r2.err
    assert r2.error_scale > 0


def test_noise_only_is_flagged_weak():
    w = np.arange(8450, 8720, 0.245)
    s = Spectrum(w, 1 + np.random.default_rng(2).normal(0, 0.1, w.size), np.full(w.size, 0.1))
    assert "weak" in measure_rv(s).flags


def test_rest_frame_shift_and_dib_mask():
    s = simulate_spectrum(30.0, snr=50, seed=8)
    shifted = Spectrum(s.wave * (1 - 30.0 / 299792.458), s.flux, s.err, rv_applied=30.0)
    r = measure_rv(shifted)
    assert abs(r.rv) < 5 * r.err and abs(r.rv_total - 30.0) < 5 * r.err


def test_outlier_is_clipped_and_bootstrap():
    s = simulate_spectrum(-60.0, snr=40, seed=9)
    s.flux[400] += 2.0
    r = measure_rv(s, n_boot=20)
    assert "clipped" in r.flags and not r.used[400]
    assert abs(r.rv + 60) < 5 * r.err and 0.3 < r.err_bootstrap / r.err < 3


def test_batch_table_dataset_and_reader(tmp_path):
    specs = [simulate_spectrum(v, snr=40, seed=i, time=2459000.0 + 10 * i, name=f"s{i}") for i, v in enumerate([-40, 0, 40, 80])]
    tab = measure_many(specs)
    assert len(tab) == 4 and np.all(np.abs(np.asarray(tab["rv"]) - [-40, 0, 40, 80]) < 20)
    cf = pytest.importorskip("combofit")
    ds = to_radial_velocity(tab)
    assert isinstance(ds, cf.RadialVelocity) and ds.rv.size == 4
    # reader: a Gaia-like table with wavelengths in nm
    s = specs[2]
    Table(dict(wavelength=s.wave / 10, flux=s.flux, flux_error=s.err)).write(tmp_path / "x.csv", format="ascii.csv")
    back = read_spectrum(tmp_path / "x.csv")
    np.testing.assert_allclose(back.wave, s.wave)
    assert abs(measure_rv(back).rv - 40) < 20


def test_cli(tmp_path):
    from gaiarvs.cli import main
    s = simulate_spectrum(25.0, snr=50, seed=4)
    p = tmp_path / "a.csv"
    Table(dict(wavelength=s.wave / 10, flux=s.flux, flux_error=s.err)).write(p, format="ascii.csv")
    out = tmp_path / "o.csv"
    assert main([str(p), "--out", str(out), "--plots", str(tmp_path / "pl")]) == 0
    row = Table.read(out, format="ascii.csv")[0]
    assert abs(row["rv"] - 25) < 15 and (tmp_path / "pl" / "a.png").exists()


def test_guide_example_runs():
    pytest.importorskip("combofit")
    import re
    from pathlib import Path
    page = (Path(__file__).parents[1] / "docs" / "guide.md").read_text()
    ns = {}
    for block in re.findall(r"```python\n(.*?)```", page, flags=re.S):
        exec(block, ns)


def test_ccf_method_recovers_velocity_and_calibrated_errors():
    pulls = []
    for k in range(40):
        v = np.random.default_rng(k).uniform(-250, 250)
        r = measure_rv(simulate_spectrum(v, snr=20, seed=700 + k), method="ccf")
        pulls.append((r.rv - v) / r.err)
    assert abs(np.mean(pulls)) < 0.4 and 0.6 < np.std(pulls) < 1.4
    assert 0.8 < r.meta["ccf_width_ratio"] < 1.2     # a matched template: CCF as narrow as the autocorrelation


def test_ccf_flags_a_too_narrow_template_and_custom_template():
    s = simulate_spectrum(10.0, snr=40, sigma=250.0, gamma=60.0, seed=3)
    narrow = measure_rv(s, method="ccf", template=gaiarvs.default_template(sigma=30.0, gamma=10.0))
    assert narrow.meta["ccf_width_ratio"] > 1.3
    shifted = Spectrum(s.wave * (1 - 10.0 / 299792.458), s.flux, s.err, rv_applied=10.0)
    assert abs(measure_rv(shifted, method="ccf").rv_total - 10.0) < 15
    with pytest.raises(ValueError):
        measure_rv(s, method="nope")


def test_flat_velocity_profile_is_flagged_and_profile_is_calibrated():
    w = np.arange(8450, 8720, 0.245)
    rng = np.random.default_rng(2)
    noise = Spectrum(w, 1 + rng.normal(0, 0.1, w.size))       # no errors given: only the residual scale is known
    r = measure_rv(noise)
    assert "flat" in r.flags
    good = measure_rv(simulate_spectrum(75.0, snr=60, seed=3))
    assert "flat" not in good.flags
    # the profile is a delta chi2 in calibrated units, whatever the scale of the data (here: no errors given)
    s = simulate_spectrum(75.0, snr=60, seed=3)
    g1 = measure_rv(s).grid_chi2
    g2 = measure_rv(Spectrum(s.wave, s.flux)).grid_chi2
    assert np.ptp(g1) > 25 and np.ptp(g2) > 25
    assert 0.2 < np.ptp(g2) / np.ptp(g1) < 5
