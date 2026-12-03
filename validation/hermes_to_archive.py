"""Write the HERMES velocities (output of hermes_all.py) into the RV_results_autoClaude archive format.

Usage: python hermes_to_archive.py hermes_all.csv ARCHIVE_DIR   (writes ARCHIVE_DIR/hermes/rv_epochs.csv and rv_summary.csv)

Columns follow the ESO tables (star, file, instrument, mjd, ..., rv, rv_err, ..., source_id); source_id is the Gaia DR3 id when the
folder is named Gaia_DR3_<id>, blank otherwise. Flag "uncertain": the velocity profile has little contrast (chi2_range < 2.5) or
the line width hit its upper bound, so the velocity may be spurious (e.g. emission-line or featureless spectra).
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(src, archive):
    d = pd.read_csv(src)
    out_dir = Path(archive) / "hermes"
    out_dir.mkdir(exist_ok=True)

    def sid(s):
        m = re.match(r"Gaia_DR3_(\d+)$", s)
        return int(m.group(1)) if m else pd.NA

    d["source_id"] = pd.array([sid(s) for s in d.star], dtype="Int64")
    bad = (d.chi2_range < 2.5) | (d.sigma >= 700)
    d["flags"] = [(f + ",uncertain") if b else f for f, b in zip(d["flags"].fillna(""), bad)]
    d["mjd"] = d.bjd - 2400000.5
    d["instrument"], d["R"], d["frame"], d["bary_added"] = "HERMES", 85000, "BARYCENT", 0.0
    d["file"] = d.star + "/normalised/" + d.file
    cols = ["star", "file", "instrument", "mjd", "snr", "R", "frame", "bary_added", "exptime", "object", "rv", "rv_err", "sigma",
            "gamma", "significance", "chi2_range", "flags", "date", "bjd", "source_id"]
    out = d[cols].rename(columns={"sigma": "gauss_sigma_kms", "gamma": "lorentz_gamma_kms"})
    out.to_csv(out_dir / "rv_epochs.csv", index=False)
    s = out.groupby("star").agg(source_id=("source_id", "first"), object=("object", "first"), n_spec=("rv", "size"),
                                mjd_min=("mjd", "min"), mjd_max=("mjd", "max"), rv_min=("rv", "min"), rv_max=("rv", "max"),
                                rv_median=("rv", "median"), rv_std=("rv", "std"), median_err=("rv_err", "median"),
                                n_uncertain=("flags", lambda x: int(x.str.contains("uncertain").sum()))).reset_index()
    s.round(3).to_csv(out_dir / "rv_summary.csv", index=False)
    print(s.round(1).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
