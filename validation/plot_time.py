"""Plot HERMES and Gaia RVS velocities against time, one row per star.

Usage: python plot_time.py RESULTS_DIR   (writes comparison_time.png there)
Each row has two panels sharing the velocity axis: the Gaia RVS epochs (2014-2017) and the HERMES epochs.
"""
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from astropy.time import Time
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


def main(res):
    res = Path(res)
    h = Table.read(res / "hermes_rvs.csv", format="ascii.csv")
    e = Table.read(res / "rvs" / "rvs_epochs.csv", format="ascii.csv")
    e = e[[not any(f in str(x) for f in ("weak", "ambiguous", "edge", "noisy")) for x in e["flags"]]]
    sids = [s for s in sorted(set(h["source_id"])) if np.any(e["source_id"] == s)]
    yr = lambda jd: Time(np.asarray(jd, float), format="jd").decimalyear
    fig = Figure(figsize=(11, 2.3 * len(sids) + 0.8))
    for i, sid in enumerate(sids):
        hs, es = h[h["source_id"] == sid], e[e["source_id"] == sid]
        th, te = yr(hs["bjd"]), yr(es["time"])
        sp = max(np.ptp(th), 1.2) + 0.3, max(np.ptp(te), 1.2) + 0.3
        gs = fig.add_gridspec(len(sids), 2, width_ratios=[sp[1], sp[0]], wspace=0.04, left=0.07, right=0.98,
                              top=1 - 0.5 / fig.get_figheight(), bottom=0.5 / fig.get_figheight(), hspace=0.5)
        a1 = fig.add_subplot(gs[i, 0])
        a2 = fig.add_subplot(gs[i, 1], sharey=a1)
        a1.errorbar(te, es["rv"], es["rv_err"], fmt="o", ms=3, color="C0", lw=0.8, label="Gaia RVS")
        a2.errorbar(th, hs["rv"], hs["err"], fmt="s", ms=4, color="C1", lw=0.8, label="HERMES")
        a1.axhline(np.mean(es["rv"]), color="C0", ls=":", lw=0.8)
        a2.axhline(np.mean(hs["rv"]), color="C1", ls=":", lw=0.8)
        a1.axhline(np.mean(hs["rv"]), color="C1", ls=":", lw=0.8)
        a1.set_xlim(te.min() - 0.15, te.max() + 0.15)
        a2.set_xlim((th.min() + th.max()) / 2 - max(np.ptp(th), 1.2) / 2 - 0.15, (th.min() + th.max()) / 2 + max(np.ptp(th), 1.2) / 2 + 0.15)
        a1.spines["right"].set_visible(False)
        a2.spines["left"].set_visible(False)
        a2.tick_params(left=False, labelleft=False)
        a1.set_ylabel("RV (km/s)", fontsize=8)
        note = "  (HERMES fit not significant: featureless spectrum)" if str(sid).startswith("524183995") else ""
        a1.set_title(f"Gaia DR4 {sid}: RVS {len(es)} epochs, HERMES {len(hs)}{note}", fontsize=8, loc="left")
        for a in (a1, a2):
            a.tick_params(labelsize=7)
            a.ticklabel_format(axis="x", useOffset=False, style="plain")
            a.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5]))
        if i == 0:
            a1.legend(fontsize=7, loc="upper left")
            a2.legend(fontsize=7, loc="upper left")
        if i == len(sids) - 1:
            a1.set_xlabel("year", fontsize=8)
            a2.set_xlabel("year", fontsize=8)
    out = res / "comparison_time.png"
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
