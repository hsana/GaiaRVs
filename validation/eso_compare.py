"""Compare ESO velocities (RV_results_autoClaude) with Gaia DR4 RVS velocities. Usage: python eso_compare.py OUTDIR"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.time import Time
from matplotlib.figure import Figure

JD_GAIA = (2456863.5, 2458863.5)      # Gaia DR4: 2014-07-25 to 2020-01-15
UNRELIABLE = {5333579693452440576}    # HD 101205: SB2-like, single-component fits unreliable (README of the ESO results)


def main(out):
    out = Path(out)
    eso = pd.read_csv(out / "eso_rvs.csv")
    rvs = pd.read_csv(out / "rvs" / "rvs_epochs.csv")
    rvs = rvs[~rvs["flags"].fillna("").str.contains("weak|ambiguous|edge|noisy")]
    rows, pairs = [], []
    for sid, g in eso.groupby("source_id"):
        r = rvs[rvs.source_id == sid]
        if len(r) == 0:
            continue
        gw = g[(g.jd > JD_GAIA[0]) & (g.jd < JD_GAIA[1])]
        d = np.abs(g.jd.values[:, None] - r.time.values[None, :])
        rows.append(dict(source_id=sid, star=g.star.iloc[0], n_eso=len(g), n_eso_in_gaia=len(gw), n_rvs=len(r),
                         eso_mean=g.rv.mean(), eso_std=g.rv.std(), rvs_mean=r.rv.mean(), rvs_std=r.rv.std(), rvs_err_med=r.rv_err.median(),
                         diff=r.rv.mean() - g.rv.mean(), min_dt=d.min(), n_pairs_30d=int((d < 30).sum()), n_pairs_5d=int((d < 5).sum()),
                         unreliable=sid in UNRELIABLE))
        for i, j in zip(*np.where(d < 30)):
            pairs.append(dict(source_id=sid, star=g.star.iloc[0], instrument=g.instrument.iloc[i], eso_jd=g.jd.iloc[i], eso_rv=g.rv.iloc[i],
                              eso_err=g.rv_err.iloc[i], rvs_jd=r.time.iloc[j], rvs_rv=r.rv.iloc[j], rvs_err=r.rv_err.iloc[j], dt=r.time.iloc[j] - g.jd.iloc[i]))
    s = pd.DataFrame(rows)
    p = pd.DataFrame(pairs)
    s.round(3).to_csv(out / "eso_comparison.csv", index=False)
    p.round(4).to_csv(out / "eso_pairs.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.drop(columns=["source_id"]).round(1).to_string())
    print("\nESO and RVS epochs within 30 d:")
    print(p.round(2).to_string() if len(p) else "none")
    ok = s[~s.unreliable]
    print("\nmean RVS-ESO (all stars, mean levels): %.1f +/- %.1f km/s (std over %d stars), median %.1f" % (ok["diff"].mean(), ok["diff"].std(), len(ok), ok["diff"].median()))

    # figure 1: mean levels
    fig = Figure(figsize=(6, 5.5)); ax = fig.add_subplot(111)
    ax.errorbar(s.eso_mean, s.rvs_mean, xerr=s.eso_std, yerr=s.rvs_std, fmt="o", color="C2", ecolor="0.6", ms=4)
    lim = [min(s.eso_mean.min(), s.rvs_mean.min()) - 15, max(s.eso_mean.max(), s.rvs_mean.max()) + 15]
    ax.plot(lim, lim, "k--", lw=0.7); ax.set_xlim(lim); ax.set_ylim(lim)
    for _, q in s.iterrows():
        ax.annotate(str(q.star).rsplit("_", 1)[0], (q.eso_mean, q.rvs_mean), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("ESO mean RV (km/s)   [bars: epoch scatter]"); ax.set_ylabel("Gaia RVS mean RV (km/s)")
    fig.tight_layout(); fig.savefig(out / "eso_means.png", dpi=110)

    # figure 2: time series for stars that have ESO epochs inside the Gaia window
    st = s[s.n_eso_in_gaia > 0].source_id.tolist()
    yr = lambda jd: Time(np.asarray(jd, float), format="jd").decimalyear
    fig = Figure(figsize=(10, 2.2 * len(st) + 0.6))
    for i, sid in enumerate(st):
        ax = fig.add_subplot(len(st), 1, i + 1)
        g, r = eso[eso.source_id == sid], rvs[rvs.source_id == sid]
        ax.errorbar(yr(r.time), r.rv, r.rv_err, fmt="o", ms=3, lw=0.7, color="C0", label="Gaia RVS")
        for k, (inst, gg) in enumerate(g.groupby("instrument")):
            ax.errorbar(yr(gg.jd), gg.rv, gg.rv_err, fmt="s", ms=4, lw=0.7, color=f"C{k + 1}", label=f"ESO {inst}")
        ax.axvspan(2014.56, 2020.04, color="0.9", zorder=0)
        ax.set_title(f"Gaia DR3 {sid} ({g.star.iloc[0].rsplit('_', 1)[0]}), grey = Gaia DR4 time span", fontsize=8, loc="left")
        ax.set_ylabel("RV (km/s)", fontsize=8); ax.tick_params(labelsize=7); ax.legend(fontsize=6, ncol=4, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "eso_time.png", dpi=100)


if __name__ == "__main__":
    main(sys.argv[1])
