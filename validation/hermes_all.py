"""Measure every normalised HERMES spectrum in the archive folder; write one row per spectrum.

Usage: python hermes_all.py OUT.csv
"""
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from hermes_rv import BASE_DIR, hermes_files, measure, read_hermes


def one(args):
    star, path = args
    base = dict(star=star, file=Path(path).name)
    try:
        with fits.open(path) as h:
            hd = h[0].header
            extra = dict(object=hd.get("OBJECT"), date=str(hd.get("DATE-AVG", ""))[:19], exptime=hd.get("EXPTIME"),
                         bvcor=hd.get("BVCOR"), snr=hd.get("SNR"))
        s = read_hermes(path)
        r = measure(s)
        c = np.asarray(r.grid_chi2, float)
        return dict(base, **extra, bjd=s.time, rv=r.rv, rv_err=r.err, sigma=r.params["sigma"], gamma=r.params["gamma"],
                    significance=r.significance, chi2_range=float(c.max() - c.min()), chi2_red=r.chi2_red if hasattr(r, "chi2_red") else np.nan,
                    flags=",".join(r.flags))
    except Exception as ex:
        return dict(base, flags=f"failed: {ex}")


def main(out):
    jobs = []
    for d in sorted(BASE_DIR.iterdir()):
        if d.is_dir():
            f = hermes_files(d)
            jobs += [(d.name, str(x)) for x in f]
            print(d.name, len(f), flush=True)
    with Pool(4) as p:
        rows = p.map(one, jobs)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out, len(rows))


if __name__ == "__main__":
    main(sys.argv[1])
