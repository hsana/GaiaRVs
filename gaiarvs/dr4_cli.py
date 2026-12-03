"""Command line for the Gaia DR4 RVS epoch spectra: ``gaiarvs-dr4 --targets list.csv --out results/``."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np


def periods_from(targets, col="P_days"):
    """``{source_id: period}`` from a target table, for the phase-folded plots (empty if there is no such column)."""
    if targets is None or col not in targets.colnames:
        return {}
    return {int(s): float(p) for s, p in zip(targets["source_id"], targets[col]) if np.isfinite(p)}


def main(argv=None):
    """Entry point of the ``gaiarvs-dr4`` command (batch analysis of a target list)."""
    from . import __version__
    from .dr4 import DEFAULT_TARGETS, GOLDEN_ROOT, RvsArchive, read_targets
    from .star import run_batch
    p = argparse.ArgumentParser(prog="gaiarvs-dr4", description="Radial velocities of all the epoch RVS spectra of a list of stars.")
    p.add_argument("--version", action="version", version=f"gaiarvs {__version__}")
    p.add_argument("--targets", default=DEFAULT_TARGETS if Path(DEFAULT_TARGETS).exists() else None,
                   help=f"CSV with a source_id column (default {DEFAULT_TARGETS})")
    p.add_argument("--ids", nargs="+", type=int, help="only these source_ids (default: all of the target list that have RVS spectra)")
    p.add_argument("--data", default=GOLDEN_ROOT, help=f"golden_sample folder (default {GOLDEN_ROOT})")
    p.add_argument("--out", default="gaiarvs_output", help="output folder (default gaiarvs_output)")
    p.add_argument("--method", choices=("fit", "ccf"), default="fit")
    p.add_argument("--vrange", nargs=2, type=float, default=(-400.0, 400.0), metavar=("VMIN", "VMAX"))
    p.add_argument("--rv-applied", type=float, default=0.0, help="velocity (km/s) already removed from the wavelength grid")
    p.add_argument("--keep-contaminated", action="store_true", help="also measure epochs flagged is_contaminated")
    p.add_argument("--free-widths", action="store_true", help="fit the line widths of every epoch (default: one common value per star)")
    p.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)), help="stars analysed in parallel")
    p.add_argument("--skip-existing", action="store_true", help="keep the results already saved in OUT for a star (default: analyse it again and overwrite)")
    p.add_argument("--plots", action="store_true", help="save diagnostic plots per star in OUT/plots")
    p.add_argument("--backend", choices=("auto", "pyarrow", "lookup"), default="auto", help="index reader (see gaiarvs.dr4)")
    p.add_argument("--no-cache", action="store_true", help="do not keep a local copy of the spectra read (~/.cache/gaiarvs)")
    args = p.parse_args(argv)

    targets = read_targets(args.targets) if args.targets else None
    if args.ids:
        ids = args.ids
    elif targets is not None:
        ids = [int(s) for s in targets["source_id"]]
    else:
        p.error("give --targets or --ids")
    archive = RvsArchive(args.data, backend=args.backend, cache_dir=False if args.no_cache else "default")
    counts = archive.epoch_counts(ids)
    ids = [i for i in ids if counts.get(i, 0) > 0]
    print(f"{len(ids)} star(s) with RVS epoch spectra")
    opts = dict(method=args.method, vrange=tuple(args.vrange), rv_applied=args.rv_applied,
                consistent_widths=not args.free_widths)
    summary, _ = run_batch(ids, archive, args.out, periods=periods_from(targets), workers=args.workers, save_plots=args.plots, skip_existing=args.skip_existing,
                           progress=lambda msg, frac: print(f"[{frac * 100:3.0f}%] {msg}", flush=True),
                           skip_contaminated=not args.keep_contaminated, **opts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
