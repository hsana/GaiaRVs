"""Command line: ``gaiarvs spectrum.csv ... --out rvs.csv``."""

import argparse
import sys
from pathlib import Path


def main(argv=None):
    """Entry point of the ``gaiarvs`` command."""
    from . import __version__
    p = argparse.ArgumentParser(prog="gaiarvs", description="Radial velocities of hot stars from Gaia RVS spectra.")
    p.add_argument("--version", action="version", version=f"gaiarvs {__version__}")
    
    p.add_argument("spectra", nargs="+", help="spectrum tables (CSV, ECSV, FITS, VOTable) with wavelength, flux[, flux_error]")
    p.add_argument("--unit", help="wavelength unit if the table has none (default: nm below 1000, else Angstrom)")
    p.add_argument("--times", nargs="+", type=float, help="epoch of each spectrum (kept in the output table)")
    p.add_argument("--rv-applied", type=float, default=0.0, help="velocity (km/s) already removed from the wavelengths")
    p.add_argument("--vrange", nargs=2, type=float, default=(-500.0, 500.0), metavar=("VMIN", "VMAX"))
    p.add_argument("--range", nargs=2, type=float, metavar=("LMIN", "LMAX"), help="wavelength range to use (Angstrom)")
    p.add_argument("--template", help="template table (rest wavelength, flux) instead of the Paschen/Ca II line model")
    p.add_argument("--fix-widths", nargs=2, type=float, metavar=("SIGMA", "GAMMA"), help="fix the Gaussian and Lorentzian widths (km/s)")
    p.add_argument("--method", choices=("fit", "ccf"), default="fit", help="line-model fit (default) or cross-correlation")
    p.add_argument("--out", default="rvs.csv", help="output table (default rvs.csv)")
    p.add_argument("--plots", help="folder for one diagnostic plot per spectrum")
    args = p.parse_args(argv)
    return _rvs(args, p)


def _rvs(args, parser):
    from . import measure_many, read_spectrum
    if args.times and len(args.times) != len(args.spectra):
        parser.error("--times needs one epoch per spectrum")
    specs = [read_spectrum(p, unit=args.unit, time=args.times[i] if args.times else float("nan"), rv_applied=args.rv_applied)
             for i, p in enumerate(args.spectra)]
    kw = dict(vrange=tuple(args.vrange), wave_range=args.range, method=args.method)
    if args.method == "fit":
        kw["fix_widths"] = args.fix_widths
    if args.template:
        t = read_spectrum(args.template, unit=args.unit)
        kw["template"] = (t.wave, t.flux)
    tab = measure_many(specs, **kw)
    tab_out = tab.copy()
    tab_out.write(args.out, overwrite=True, format="ascii.csv")
    for r in tab.meta["results"]:
        print(r.summary() if r is not None else "failed")
    if args.plots:
        import matplotlib
        matplotlib.use("Agg")
        folder = Path(args.plots)
        folder.mkdir(parents=True, exist_ok=True)
        for r in tab.meta["results"]:
            if r is not None:
                r.plot().savefig(folder / f"{r.name}.png", dpi=130)
    print(f"table written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
