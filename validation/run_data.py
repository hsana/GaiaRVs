"""Measure the HERMES spectra and the Gaia DR4 RVS epochs of the stars they have in common.

Usage: python run_data.py OUTDIR   (HERMES velocities -> hermes_rvs.csv, RVS analysis -> rvs/, written in OUTDIR)
"""
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack

from gaiarvs import RvsArchive, read_targets, run_batch
from hermes_rv import hermes_files, measure, read_hermes

BASE = Path("/STER/GaiaBH/archive/spectra/HERMES_spectra")


def one(args):
    sid, path = args
    try:
        s = read_hermes(path)
        r = measure(s)
        return dict(source_id=sid, file=Path(path).name, bjd=s.time, date=s.meta["date"][:10], rv=r.rv, err=r.err,
                    sigma=r.params["sigma"], gamma=r.params["gamma"], significance=r.significance, flags=",".join(r.flags))
    except Exception as ex:
        return dict(source_id=sid, file=Path(path).name, bjd=np.nan, date="", rv=np.nan, err=np.nan, sigma=np.nan, gamma=np.nan,
                    significance=np.nan, flags=f"failed: {ex}")


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tg = read_targets()
    dr3 = {int(d): int(s) for s, d in zip(tg["source_id"], tg["dr3_source_id"])}
    arch = RvsArchive()
    jobs, stars = [], []
    for d in sorted(BASE.glob("Gaia_DR3_*")):
        gid = int(re.search(r"(\d+)$", d.name).group(1))
        sid = dr3.get(gid)
        if sid is None or arch.epoch_counts([sid])[sid] == 0:
            continue
        files = hermes_files(d)
        stars.append(sid)
        jobs += [(sid, str(f)) for f in files]
        print(f"{d.name} -> DR4 {sid}: {len(files)} HERMES spectra", flush=True)
    with Pool(4) as pool:
        rows = pool.map(one, jobs)
    Table(rows=rows).write(out / "hermes_rvs.csv", format="ascii.csv", overwrite=True)
    print("HERMES done", flush=True)
    periods = {int(s): float(p) for s, p in zip(tg["source_id"], tg["P_days"])}
    run_batch(stars, arch, out / "rvs", periods=periods, workers=3, save_plots=True,
              progress=lambda m, f: print(f"[{f * 100:3.0f}%] {m}", flush=True))


if __name__ == "__main__":
    main(sys.argv[1])
