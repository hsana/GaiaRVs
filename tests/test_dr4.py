"""DR4 reader, star analysis, batch, command line and GUI, on a synthetic copy of the golden-sample layout."""

import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from astropy.table import Table

from gaiarvs import simulate_spectrum
from gaiarvs.dr4 import JD_TCB_ORIGIN, RvsArchive, read_targets, rvs_wavelengths, tcb_to_tdb
from gaiarvs.star import analyse_star, run_batch

SID_A, SID_B, SID_C = 111111111111111111, 222222222222222222, 333333333333333333
K, P = 45.0, 37.0


def _epochs(sid, rvs, t0, snr, contaminated=()):
    rows = []
    for i, v in enumerate(rvs):
        s = simulate_spectrum(v, snr=snr, wave_range=(8460.0, 8700.5), step=0.25, seed=int(sid % 1000) + i)
        flux = s.flux.astype(np.float32)
        flux[:3] = np.nan
        err = s.err.astype(np.float32)
        err[:3] = np.nan
        rows.append(dict(solution_id=1, source_id=sid, transit_id=sid + i, flux=flux.tolist(), flux_error=err.tolist(),
                         obs_time_rv=t0 + 10.0 * i, combined_ccds=3, deblended_ccds=0, combined_ccd_in_index=[0], index=[0],
                         normalisation_method=3, is_contaminated=i in contaminated))
    return rows


@pytest.fixture(scope="module")
def golden(tmp_path_factory):
    root = tmp_path_factory.mktemp("golden")
    t = np.arange(10) * 10.0 + 3000.0
    rows_a = _epochs(SID_A, K * np.sin(2 * np.pi * t / P) - 20.0, 3000.0, 60.0, contaminated=(4,))
    rows_b = _epochs(SID_B, np.full(8, 30.0), 3005.0, 60.0)
    rows_c = _epochs(SID_C, np.full(5, 0.0), 3002.0, 60.0)
    rel = "data/region=000/sector_001/Rvs_000_001_001.parquet"
    (root / "RvsEpochSpectrumGoldenSample" / Path(rel).parent).mkdir(parents=True)
    (root / "idx_epoch_spectrum_rvs").mkdir()
    # two row groups: A+B in the first, C in the second (sorted by source_id)
    tab1, tab2 = pa.Table.from_pylist(rows_a + rows_b), pa.Table.from_pylist(rows_c)
    with pq.ParquetWriter(root / "RvsEpochSpectrumGoldenSample" / rel, tab1.schema) as w:
        w.write_table(tab1)
        w.write_table(tab2)
    idx = root / "idx_epoch_spectrum_rvs"
    pq.write_table(pa.table(dict(file_id=pa.array([0], pa.int32()), path=[rel], num_rows=[len(rows_a + rows_b + rows_c)],
                                 num_row_groups=pa.array([2], pa.int32()), bytes=[1])), idx / "files.parquet")
    pq.write_table(pa.table(dict(source_id=pa.array([SID_A, SID_B, SID_C], pa.int64()), file_id=pa.array([0, 0, 0], pa.int32()),
                                 row_group=pa.array([0, 0, 1], pa.int32()), n_rows=pa.array([10, 8, 5], pa.int32()))),
                   idx / "source_index.parquet")
    return root


def test_wavelength_grid_and_time():
    w = rvs_wavelengths()
    assert w.size == 961 and w[0] == 8460.0 and abs(w[-1] - 8700.0) < 1e-9
    jd = 2457000.0
    assert abs(tcb_to_tdb(jd) - jd) < 3e-4 and tcb_to_tdb(jd) < jd       # TDB runs behind TCB by about 17-19 s here


def test_read_targets(tmp_path):
    p = tmp_path / "t.csv"
    Table(dict(source_id=[6056812569338978176, 5], g_mag=[7.3, 12.0])).write(p, format="ascii.csv")
    t = read_targets(p)
    assert t["source_id"].dtype == np.int64 and t["source_id"][0] == 6056812569338978176
    with pytest.raises(KeyError):
        read_targets(p, id_col="nope")


@pytest.mark.parametrize("backend", ["pyarrow", "lookup"])
def test_archive_reads_epochs(golden, tmp_path, backend):
    if backend == "lookup":
        pytest.importorskip("gaia_lookup", reason="gaia_lookup is on /STER only")
    a = RvsArchive(golden, backend=backend, cache_dir=tmp_path / "cache")
    sp = a.spectra(SID_A)
    assert len(sp) == 9 and a.backend == backend                      # one contaminated epoch left out
    assert len(a.spectra(SID_A, skip_contaminated=False)) == 10
    assert np.all(np.diff([s.time for s in sp]) > 0)                    # time order
    assert abs(sp[0].time - float(tcb_to_tdb(3000.0 + JD_TCB_ORIGIN))) < 1e-9
    good = np.isfinite(sp[0].flux)
    assert sp[0].wave[0] == 8460.0 and not good[0] and np.all(sp[0].err[good] > 0) and not np.isfinite(sp[0].err[~good]).any()
    assert a.spectra(123) == []
    assert a.epoch_counts([SID_A, SID_C, 123]) == {123: 0, SID_A: 10, SID_C: 5}
    assert (tmp_path / "cache" / f"rvs_{SID_A}.npz").exists()
    again = RvsArchive(golden, cache_dir=tmp_path / "cache").spectra(SID_A)    # from the cache
    np.testing.assert_allclose(again[3].flux, sp[3].flux, equal_nan=True)


def test_archive_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        RvsArchive(tmp_path)


def test_analyse_star_recovers_orbit_and_constant(golden):
    a = RvsArchive(golden, cache_dir=False)
    an = analyse_star(SID_A, a.spectra(SID_A), period=P)
    t = np.asarray(an.table["time"]) - float(tcb_to_tdb(JD_TCB_ORIGIN))
    truth = K * np.sin(2 * np.pi * (t - 0.0) / P) - 20.0
    rv = np.asarray(an.table["rv"])
    # skip the contaminated epoch (index 4) which was removed: compare the velocity changes, not the absolute scale
    t_all = np.arange(10) * 10.0 + 3000.0
    truth = np.delete(K * np.sin(2 * np.pi * t_all / P) - 20.0, 4)
    assert np.all(an.used) and np.std(rv - truth) < 15
    assert an.summary["p_const"] < 1e-6 and an.summary["n_used"] == 9
    b = analyse_star(SID_B, a.spectra(SID_B))
    assert b.summary["p_const"] > 1e-3 and abs(b.summary["rv_mean"] - 30.0) < 10 and b.summary["rv_std"] < 10


def test_noisy_epochs_are_left_out():
    sp = [simulate_spectrum(0.0, snr=2.0, depths={"paschen": 0.01, "caii": 0.0}, time=3000.0 + i, seed=i, name=f"n{i}") for i in range(6)]
    an = analyse_star(1, sp)
    assert not an.used.any() and np.isnan(an.summary["rv_mean"])


def test_batch_with_processes_and_plots(golden, tmp_path):
    a = RvsArchive(golden, cache_dir=False)
    msgs = []
    summary, epochs = run_batch([SID_A, SID_B, 123], a, tmp_path / "out", periods={SID_A: P}, workers=2, save_plots=True,
                                progress=lambda m, f: msgs.append((m, f)))
    assert len(summary) == 3 and set(np.asarray(epochs["source_id"])) == {SID_A, SID_B}
    assert (tmp_path / "out" / "rvs_summary.csv").exists() and (tmp_path / "out" / "rvs_epochs.csv").exists()
    for f in ("rv", "dynamic", "epoch_fit"):
        assert (tmp_path / "out" / "plots" / f"{SID_A}_{f}.png").exists()
    assert msgs[-1][1] == 1.0 and any("no RVS" in m for m, _ in msgs)


def test_batch_cancel(golden, tmp_path):
    import threading
    ev = threading.Event()
    ev.set()
    summary, _ = run_batch([SID_A], RvsArchive(golden, cache_dir=False), tmp_path / "c", cancel=ev)
    assert len(summary) == 0


def test_dr4_cli(golden, tmp_path):
    from gaiarvs.dr4_cli import main
    tg = tmp_path / "t.csv"
    Table(dict(source_id=[SID_B, SID_C, 5], P_days=[10.0, 20.0, 30.0])).write(tg, format="ascii.csv")
    out = tmp_path / "res"
    assert main(["--targets", str(tg), "--data", str(golden), "--out", str(out), "--workers", "1", "--no-cache"]) == 0
    s = Table.read(out / "rvs_summary.csv", format="ascii.csv")
    assert sorted(s["source_id"]) == sorted([SID_B, SID_C])


def test_gui_click_to_analysis(golden, tmp_path):
    tk = pytest.importorskip("tkinter")
    try:
        from gaiarvs.gui import App
        tg = tmp_path / "t.csv"
        Table(dict(source_id=[SID_A, SID_B, 5], g_mag=[8.0, 9.0, 10.0], P_days=[P, 11.0, 12.0])).write(tg, format="ascii.csv")
        app = App(str(tg), str(golden))
    except tk.TclError:
        pytest.skip("no display")
    try:
        import time
        t0 = time.time()
        while not app.counts and time.time() - t0 < 30:
            app.update()
            time.sleep(0.02)
        assert app.counts == {5: 0, SID_A: 10, SID_B: 8}
        assert app.tree.item(str(SID_A), "values")[4] == "10"
        app.v_out.set(str(tmp_path / "res"))                 # never write into the user's folder from a test
        app.reload_saved()
        calls = []
        real_spectra = app.ensure_archive().spectra
        app.ensure_archive().spectra = lambda sid, **kw: (calls.append(sid), real_spectra(sid, **kw))[1]
        app.tree.selection_set(str(SID_A))
        app.analyse()                                       # the threaded path used by the button
        t0 = time.time()
        while SID_A not in app.analyses and time.time() - t0 < 120:
            app.update()
            time.sleep(0.02)
        assert SID_A in app.analyses and calls == [SID_A]
        app.update()
        from gaiarvs.store import has_analysis
        assert has_analysis(tmp_path / "res", SID_A) and app.tree.item(str(SID_A), "values")[8] == "✓"   # saved on disk
        assert sorted(k[1] for k in app.windows) == ["Dynamic spectrum", "Epoch fit", "Epoch table", "RV curve"]
        assert app.tree.item(str(SID_A), "values")[5] != ""                # mean RV shown in the table
        # analysing a saved star again asks: cancel, show the saved results, or overwrite them
        asked = []
        first = app.analyses[SID_A]
        app.ask_overwrite = lambda sid, info: (asked.append((sid, info["summary"]["n_epochs"])), None)[1]
        app.analyse(SID_A)
        app.update()
        assert asked == [(SID_A, 9)] and calls == [SID_A] and app.analyses[SID_A] is first        # cancel: nothing happens
        app.ask_overwrite = lambda sid, info: "show"
        app.analyse(SID_A)
        app.update()
        assert calls == [SID_A] and app.analyses[SID_A] is not first                            # loaded from disk, not recomputed
        assert np.allclose(np.asarray(app.analyses[SID_A].table["rv"]), np.asarray(first.table["rv"]))
        app.ask_overwrite = lambda sid, info: "overwrite"
        app.analyse(SID_A)
        t0 = time.time()
        while calls != [SID_A, SID_A] and time.time() - t0 < 120:
            app.update()
            time.sleep(0.02)
        assert calls == [SID_A, SID_A]
        app.select_epoch(SID_A, 1)
        assert app.windows[(SID_A, "Epoch fit")].i.get() == 1
        for w in app.windows.values():
            if hasattr(w, "fig"):
                assert w.fig.axes                                          # something was drawn
        app.v_filter.set("2222")
        assert [int(i) for i in app.tree.get_children()] == [SID_B]
        assert app.ids_for("with") == [SID_A, SID_B]
        from gaiarvs.gui import BatchDialog
        d = BatchDialog(app)
        d.scope.set("with")
        d.plots.set(False)
        d.workers.set(1)
        asked_batch = []
        app.ask_existing_batch = lambda n_exist, n_total, out: (asked_batch.append((n_exist, n_total)), "skip")[1]
        d.start()
        t0 = time.time()
        while not (tmp_path / "res" / "rvs_summary.csv").exists() and time.time() - t0 < 120:
            app.update()
            time.sleep(0.05)
        for _ in range(20):
            app.update()
            time.sleep(0.02)
        assert asked_batch == [(1, 2)] and (tmp_path / "res" / "rvs_summary.csv").exists()
        assert calls.count(SID_A) == 2 and SID_B in app.saved and has_analysis(tmp_path / "res", SID_B)   # A kept, B analysed
        assert SID_B in app.summaries
    finally:
        app.destroy()


@pytest.mark.skipif(not Path("/STER/gaiaDR4/data/golden_sample/idx_epoch_spectrum_rvs").is_dir(), reason="needs /STER")
def test_real_data_first_target():
    a = RvsArchive(cache_dir=False)
    sp = a.spectra(6056812569338978176)
    assert len(sp) == 68 and len(sp[0]) == 961
    an = analyse_star(6056812569338978176, sp[:6])
    assert an.used.all() and abs(an.summary["rv_mean"]) < 120
