"""Run the RVS analysis on the stars of eso/eso_rvs.csv. Usage: python eso_run.py OUTDIR"""
import sys
from pathlib import Path

import pandas as pd

from gaiarvs import RvsArchive, run_batch


def main(out):
    out = Path(out)
    ids = sorted(set(pd.read_csv(out / "eso_rvs.csv").source_id))
    run_batch(ids, RvsArchive(), out / "rvs", workers=3, save_plots=False,
              progress=lambda m, f: print(f"[{f * 100:3.0f}%] {m}", flush=True))


if __name__ == "__main__":
    main(sys.argv[1])
