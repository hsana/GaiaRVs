import numpy as np
import pytest

from gaiarvs import simulate_spectrum
from gaiarvs.star import analyse_star, run_batch
from gaiarvs.store import has_analysis, load_analysis, save_analysis, saved_summaries, star_dir


def _an(sid=7, n=5, snr=50.0, depths=None):
    sp = [simulate_spectrum(v, snr=snr, depths=depths, time=2457000.5 + 10 * i, seed=i, name=f"e{i}", )
          for i, v in enumerate(np.linspace(-40, 60, n))]
    sp[1].meta = {"transit_id": 5, "contaminated": False}
    return analyse_star(sid, sp, period=12.5, vrange=(-300.0, 300.0))


def test_save_load_roundtrip(tmp_path):
    an = _an()
    d = save_analysis(an, tmp_path)
    assert d == star_dir(tmp_path, 7) and has_analysis(tmp_path, 7) and not has_analysis(tmp_path, 8)
    back = load_analysis(tmp_path, 7)
    assert back.table.colnames == an.table.colnames and back.period == 12.5 and back.options["vrange"] == (-300.0, 300.0)
    np.testing.assert_allclose(np.asarray(back.table["rv"]), np.asarray(an.table["rv"]))
    assert back.summary["rv_mean"] == an.summary["rv_mean"] and back.spectra[1].meta == {"transit_id": 5, "contaminated": False}
    for a, b in zip(an.results, back.results):
        np.testing.assert_allclose(a.model, b.model, atol=1e-5)
        assert a.flags == b.flags and a.params == b.params and a.rv == b.rv
    for f in (back.results[0].plot, ):                                        # diagnostics can be redrawn from disk
        assert f().axes
    assert list(saved_summaries(tmp_path)) == [7] and saved_summaries(tmp_path)[7]["summary"]["n_epochs"] == 5
    assert load_analysis(tmp_path, 8) is None


def test_combofit_files_are_readable_by_combofit(tmp_path):
    cf_config = pytest.importorskip("combofit.config")
    yaml = pytest.importorskip("yaml")
    an = _an()
    d = save_analysis(an, tmp_path)
    assert (d / "combofit_rv.csv").read_text().splitlines()[0] == "bjd,rv,err,comp"
    spec = yaml.safe_load((d / "combofit_rv.yaml").read_text())[0]
    ds = cf_config.dataset_from_config(spec, base_dir=d)
    assert type(ds).__name__ == "RadialVelocity" and ds.instrument == "GaiaRVS" and ds.rv.size == 5
    np.testing.assert_allclose(ds.t, np.asarray(an.table["time"]), atol=1e-6)         # BJD TDB, not converted
    np.testing.assert_allclose(ds.rv, np.asarray(an.table["rv"]), atol=1e-3)
    np.testing.assert_allclose(ds.err, np.asarray(an.table["rv_err"]), atol=1e-3)
    assert set(ds.component) == {1}


def test_combofit_files_only_hold_epochs_in_use(tmp_path):
    an = _an(n=5)
    flagged = np.asarray(an.table["flags"], dtype=object)
    assert an.used.all()
    an.results[2].flags.append("noisy")                                       # one epoch becomes unusable
    save_analysis(an, tmp_path)
    assert len((star_dir(tmp_path, 7) / "combofit_rv.csv").read_text().splitlines()) == 1 + 4
    noisy = _an(snr=2.0, depths={"paschen": 0.01, "caii": 0.0})
    assert not noisy.used.any()
    save_analysis(noisy, tmp_path)                                            # stale files of an earlier analysis are removed
    assert not (star_dir(tmp_path, 7) / "combofit_rv.csv").exists()


def test_batch_skip_existing(tmp_path):
    class Archive:                                                            # a reader that must not be used for kept stars
        def __init__(self):
            self.calls = []

        def spectra(self, sid, **kw):
            self.calls.append(sid)
            return [simulate_spectrum(v, snr=50, time=3000.0 + i, seed=i, name=f"{sid}_{i}") for i, v in enumerate((-20, 10, 40, 0))]
    arch = Archive()
    run_batch([1, 2], arch, tmp_path)
    assert arch.calls == [1, 2] and has_analysis(tmp_path, 1) and has_analysis(tmp_path, 2)
    msgs = []
    summary, epochs = run_batch([1, 2, 3], arch, tmp_path, skip_existing=True, progress=lambda m, f: msgs.append(m))
    assert arch.calls == [1, 2, 3]                                           # only the new star was read
    assert sum("kept the results" in m for m in msgs) == 2 and len(summary) == 3 and set(np.asarray(epochs["source_id"])) == {1, 2, 3}
    run_batch([1], arch, tmp_path)                                           # overwrite is the default
    assert arch.calls == [1, 2, 3, 1]


def test_to_radial_velocity_matches_the_files(tmp_path):
    pytest.importorskip("combofit")
    from gaiarvs import to_radial_velocity
    an = _an()
    ds = to_radial_velocity(an.table)
    d = save_analysis(an, tmp_path)
    import yaml
    from combofit.config import dataset_from_config
    ref = dataset_from_config(yaml.safe_load((d / "combofit_rv.yaml").read_text())[0], base_dir=d)
    assert ds.instrument == ref.instrument == "GaiaRVS"
    np.testing.assert_allclose(ds.t, ref.t, atol=1e-6)
    np.testing.assert_allclose(ds.rv, ref.rv, atol=1e-3)
