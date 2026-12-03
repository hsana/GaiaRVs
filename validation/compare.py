"""Compare the Gaia DR4 RVS velocities with HERMES velocities of the same stars.

Usage: python compare.py RESULTS_DIR   (the folder written by run_data.py)
"""
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from matplotlib.figure import Figure

JD_GAIA = (2456863.5, 2457900.0)          # Gaia DR4: 2014-07-25 to 2017-05-28 (approximately)


def stats(rv):
    rv = np.asarray(rv, float)
    return dict(n=len(rv), mean=float(np.mean(rv)), median=float(np.median(rv)), std=float(np.std(rv, ddof=1)) if len(rv) > 1 else np.nan,
                lo=float(rv.min()), hi=float(rv.max()))


def main(res):
    res = Path(res)
    h = Table.read(res / "hermes_rvs.csv", format="ascii.csv")
    e = Table.read(res / "rvs" / "rvs_epochs.csv", format="ascii.csv")
    good = np.array([not any(f in str(x) for f in ("weak", "ambiguous", "edge", "noisy")) for x in e["flags"]])
    e = e[good]
    hok = np.array([np.isfinite(r) and "failed" not in str(f) for r, f in zip(h["rv"], h["flags"])])
    h = h[hok]
    rows = []
    for sid in sorted(set(h["source_id"])):
        hs, es = h[h["source_id"] == sid], e[e["source_id"] == sid]
        if len(es) == 0:
            continue
        a, b = stats(es["rv"]), stats(hs["rv"])
        w = 1 / np.asarray(es["rv_err"], float) ** 2
        near = int(np.sum((np.asarray(hs["bjd"]) > JD_GAIA[0]) & (np.asarray(hs["bjd"]) < JD_GAIA[1])))
        rows.append(dict(source_id=sid, n_rvs=a["n"], rvs_mean=a["mean"], rvs_wmean=float(np.sum(w * es["rv"]) / w.sum()), rvs_median=a["median"],
                         rvs_std=a["std"], rvs_err_med=float(np.median(es["rv_err"])), n_hermes=b["n"], hermes_mean=b["mean"],
                         hermes_median=b["median"], hermes_std=b["std"], hermes_err_med=float(np.median(hs["err"])),
                         diff_mean=a["mean"] - b["mean"], diff_median=a["median"] - b["median"], n_hermes_in_gaia_window=near))
    tab = Table(rows=rows)
    tab.write(res / "comparison.csv", format="ascii.csv", overwrite=True)
    tab_p = tab.copy()
    for c in tab_p.colnames:
        if tab_p[c].dtype.kind == "f":
            tab_p[c].info.format = ".1f"
    tab_p.pprint(max_width=250, max_lines=40)

    # figure 1: RV values of both instruments, star by star
    n = len(tab)
    fig = Figure(figsize=(10, 1.35 * n + 1))
    axs = fig.subplots(n, 1, sharex=False)
    for ax, r in zip(np.atleast_1d(axs), tab):
        sid = r["source_id"]
        es, hs = e[e["source_id"] == sid], h[h["source_id"] == sid]
        ax.errorbar(es["rv"], np.full(len(es), 1.0) + np.random.default_rng(0).uniform(-0.2, 0.2, len(es)), xerr=es["rv_err"], fmt="o", ms=3,
                    color="C0", lw=0.6, label="Gaia RVS epochs")
        ax.errorbar(hs["rv"], np.full(len(hs), 0.0) + np.random.default_rng(1).uniform(-0.2, 0.2, len(hs)), xerr=hs["err"], fmt="s", ms=4,
                    color="C1", lw=0.6, label="HERMES")
        ax.axvline(r["rvs_mean"], color="C0", lw=0.8, ls=":")
        ax.axvline(r["hermes_mean"], color="C1", lw=0.8, ls=":")
        ax.set_yticks([0, 1], ["HERMES", "RVS"])
        ax.set_ylim(-0.6, 1.6)
        ax.set_title(f"Gaia DR4 {sid}: RVS {r['n_rvs']} epochs, HERMES {r['n_hermes']}; mean RVS - HERMES = {r['diff_mean']:.1f} km/s", fontsize=8, loc="left")
    np.atleast_1d(axs)[-1].set_xlabel("radial velocity (km/s)")
    fig.tight_layout()
    fig.savefig(res / "comparison_strips.png", dpi=110)

    # figure 2: means against each other
    f2 = Figure(figsize=(5.5, 5.2))
    ax = f2.subplots()
    ax.errorbar(tab["hermes_mean"], tab["rvs_mean"], xerr=np.nan_to_num(tab["hermes_std"]), yerr=tab["rvs_std"], fmt="o", color="C2", ecolor="0.6")
    for r in tab:
        ax.annotate(str(r["source_id"])[-5:], (r["hermes_mean"], r["rvs_mean"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    lim = np.array([min(tab["hermes_mean"].min(), tab["rvs_mean"].min()), max(tab["hermes_mean"].max(), tab["rvs_mean"].max())])
    lim = lim + np.array([-30, 30])
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("HERMES mean RV (km/s)   [bars: epoch scatter]")
    ax.set_ylabel("Gaia RVS mean RV (km/s)")
    f2.tight_layout()
    f2.savefig(res / "comparison_means.png", dpi=110)

    # epochs close in time (HERMES inside the Gaia window)
    for r in tab:
        if r["n_hermes_in_gaia_window"]:
            sid = r["source_id"]
            hs = h[(h["source_id"] == sid) & (h["bjd"] > JD_GAIA[0]) & (h["bjd"] < JD_GAIA[1])]
            es = e[e["source_id"] == sid]
            print(f"\nStar {sid}: HERMES epochs inside the Gaia window and the nearest RVS epochs")
            for x in hs:
                dt = np.abs(np.asarray(es["time"]) - x["bjd"])
                k = np.argsort(dt)[:3]
                print(f"  HERMES BJD {x['bjd']:.2f} ({x['date']}): RV {x['rv']:.1f} ± {x['err']:.1f}")
                for j in k:
                    print(f"     RVS at {es['time'][j]:.2f} (dt = {es['time'][j] - x['bjd']:+.1f} d): RV {es['rv'][j]:.1f} ± {es['rv_err'][j]:.1f}")


if __name__ == "__main__":
    main(sys.argv[1])
