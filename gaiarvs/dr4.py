"""Reading Gaia DR4 RVS epoch spectra (golden sample) and target lists.

The golden-sample data are Parquet files (one row = one epoch spectrum, a "transit", of one source), with an index
that maps a ``source_id`` to its file and row group. By default the index files are read with filtered Parquet
reads (about 4 s for a list of 100 sources). ``backend="lookup"`` uses ``gaia_lookup.EpochIndex`` instead (the
module on ``/STER/gaiaDR4/data/gaia_lookup``, found through ``PYTHONPATH`` or ``GAIA_LOOKUP_PATH``): it returns
identical spectra but loads the whole 35-million-row index into memory first (about 25 s).

**The wavelength grid is not in the files; it is documented by Gaia DR4** (CU6 epoch data products: the CCD spectra of a transit are
normalised, interpolated onto a fixed wavelength grid of 846-870 nm with a step of 0.025 nm, and averaged). That is 961 pixels,
``8460 + 0.25 * i`` Å. Change it with ``wave0``/``step``.

The wavelengths are **vacuum** wavelengths, as are the line wavelengths used here (a stack of the epochs of hot stars is consistent with this: P13-P15
fall within 0.5 Å of their vacuum values on the grid; the air values are 2.4 Å lower).

**Not stated in the documentation we have, and therefore open:**

* *Frame*: velocities are relative to the frame of this grid. Give ``rv_applied`` if a correction was already applied.
* *Time*: ``obs_time_rv`` is JD(TCB) minus 2455197.5 (from the file's VOTable header); it is converted to BJD(TDB).
"""

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

from .spectrum import Spectrum

__all__ = ["GOLDEN_ROOT", "DEFAULT_TARGETS", "rvs_wavelengths", "tcb_to_tdb", "read_targets", "RvsArchive"]

GOLDEN_ROOT = "/STER/gaiaDR4/data/golden_sample"
DEFAULT_TARGETS = "/STER/GaiaBH/high_prob_stars.csv"
PRODUCT = "RvsEpochSpectrumGoldenSample"
INDEX = "idx_epoch_spectrum_rvs"
GAIA_LOOKUP_DIR = "/STER/gaiaDR4/data/gaia_lookup"
JD_TCB_ORIGIN = 2455197.5
_COLUMNS = ["source_id", "transit_id", "flux", "flux_error", "obs_time_rv", "is_contaminated", "combined_ccds"]


def rvs_wavelengths(n=961, wave0=8460.0, step=0.25):
    """Wavelengths (Å) of the pixels of a DR4 epoch RVS spectrum (the grid documented by Gaia DR4, see the module documentation)."""
    return wave0 + step * np.arange(n)


def tcb_to_tdb(jd_tcb):
    """JD(TDB) from JD(TCB): TDB = TCB - L_B (JD - 2443144.5003725) + TDB0 (IAU 2006 B3)."""
    jd = np.asarray(jd_tcb, dtype=float)
    return jd - 1.550519768e-8 * (jd - 2443144.5003725) - 6.55e-5 / 86400.0


def read_targets(path=DEFAULT_TARGETS, id_col="source_id"):
    """Read a target list (CSV with at least a ``source_id`` column) as an astropy Table; ids as int64."""
    from astropy.table import Table
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab = Table.read(str(path), format="ascii.csv")
    if id_col not in tab.colnames:
        raise KeyError(f"{path} has no column {id_col!r}; columns: {tab.colnames}")
    tab[id_col] = np.asarray(tab[id_col], dtype=np.int64)
    return tab


class RvsArchive:
    """The RVS epoch spectra of a Gaia DR4 golden-sample folder.

    Parameters
    ----------
    root : path
        Folder containing ``RvsEpochSpectrumGoldenSample`` and ``idx_epoch_spectrum_rvs``.
    backend : {"auto", "lookup", "pyarrow"}
        ``"pyarrow"``: filtered reads of the index files; ``"lookup"``: ``gaia_lookup.EpochIndex`` (slower to start,
        see the module documentation); ``"auto"``: ``"pyarrow"``.
    cache_dir : path or None
        Folder for a copy of each source's spectra (``.npz``), so that a second look is instant
        (default ``~/.cache/gaiarvs``; ``None`` or ``False`` to disable).
    wave0, step : float
        Wavelength grid (see the module documentation).
    """

    def __init__(self, root=GOLDEN_ROOT, backend="auto", cache_dir="default", wave0=8460.0, step=0.25):
        self.root = Path(root).expanduser()
        self.data_dir, self.index_dir = self.root / PRODUCT, self.root / INDEX
        for d in (self.data_dir, self.index_dir):
            if not d.is_dir():
                raise FileNotFoundError(f"{d} not found: is {self.root} the golden_sample folder?")
        self.wave0, self.step = wave0, step
        if cache_dir == "default":
            cache_dir = Path(os.environ.get("GAIARVS_CACHE", Path.home() / ".cache" / "gaiarvs"))
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._lookup = None
        self._files = None
        if backend not in ("auto", "lookup", "pyarrow"):
            raise ValueError("backend must be 'auto', 'lookup' or 'pyarrow'")
        self._backend_request = backend
        self.backend = None

    # -- lookup of the rows ----------------------------------------------------------
    def _open_backend(self):
        if self.backend:
            return
        if self._backend_request == "lookup":
            try:
                for p in (os.environ.get("GAIA_LOOKUP_PATH"), GAIA_LOOKUP_DIR):
                    if p and p not in sys.path and Path(p).is_dir():
                        sys.path.append(p)
                from gaia_lookup import EpochIndex
                self._lookup = EpochIndex(PRODUCT, root=self.root, output="arrow")
                self.backend = "lookup"
                return
            except Exception as ex:
                raise RuntimeError(f"gaia_lookup is not usable: {ex}") from ex
        self.backend = "pyarrow"

    def _fetch_table(self, ids):
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        self._open_backend()
        ids = np.unique(np.asarray(ids, dtype=np.int64))
        if self.backend == "lookup":
            return self._lookup.get(ids.tolist(), columns=_COLUMNS, output="arrow", warn_missing=False)
        loc = pq.read_table(self.index_dir / "source_index.parquet", columns=["source_id", "file_id", "row_group"],
                            filters=[("source_id", "in", ids.tolist())]).to_pandas()
        if self._files is None:
            f = pq.read_table(self.index_dir / "files.parquet", columns=["file_id", "path"]).to_pandas()
            self._files = dict(zip(f.file_id, f.path))
        tables = []
        for fid, g in loc.groupby("file_id"):
            t = pq.ParquetFile(self.data_dir / self._files[fid]).read_row_groups(sorted(set(g.row_group)), columns=_COLUMNS)
            keep = pa.array(np.unique(g.source_id.values)).cast(t.schema.field("source_id").type)
            tables.append(t.filter(pc.is_in(t["source_id"], value_set=keep)))
        if not tables:
            return pq.ParquetFile(self.data_dir / next(iter(self._files.values())) if self._files else "").schema_arrow.empty_table()
        return pa.concat_tables(tables)

    def epoch_counts(self, source_ids):
        """Number of epoch spectra of each source (``{source_id: n}``, 0 when absent), from the index (cached)."""
        import pyarrow.parquet as pq
        ids = [int(i) for i in np.unique(np.asarray(source_ids, dtype=np.int64))]
        cache = self.cache_dir / "counts.json" if self.cache_dir else None
        known = {}
        if cache and cache.exists():
            try:
                known = {int(k): v for k, v in json.loads(cache.read_text()).get(str(self.root), {}).items()}
            except (ValueError, OSError):
                known = {}
        todo = [i for i in ids if i not in known]
        if todo:
            t = pq.read_table(self.index_dir / "source_index.parquet", columns=["source_id", "n_rows"],
                              filters=[("source_id", "in", todo)]).to_pandas()
            got = t.groupby("source_id").n_rows.sum().to_dict()
            known.update({i: int(got.get(i, 0)) for i in todo})
            if cache:
                try:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    allc = json.loads(cache.read_text()) if cache.exists() else {}
                    allc[str(self.root)] = {str(k): v for k, v in known.items()}
                    cache.write_text(json.dumps(allc))
                except (OSError, ValueError):
                    pass
        return {i: known[i] for i in ids}

    # -- spectra ---------------------------------------------------------------------
    def _cache_file(self, sid):
        return self.cache_dir / f"rvs_{int(sid)}.npz" if self.cache_dir else None

    def _to_arrays(self, table, sid):
        import pyarrow.compute as pc
        t = table.filter(pc.equal(table["source_id"], int(sid)))
        if t.num_rows == 0:
            return None
        flux = np.array(t["flux"].to_pylist(), dtype=np.float32)
        err = np.array(t["flux_error"].to_pylist(), dtype=np.float32)
        return dict(flux=flux, err=err, time=np.asarray(t["obs_time_rv"].to_numpy(zero_copy_only=False), float),
                    transit=np.asarray(t["transit_id"].to_numpy(zero_copy_only=False), np.int64),
                    contaminated=np.asarray(t["is_contaminated"].to_numpy(zero_copy_only=False), bool),
                    nccd=np.asarray(t["combined_ccds"].to_numpy(zero_copy_only=False), int))

    def fetch(self, source_ids, progress=None):
        """Raw epoch arrays of several sources at once (one read per file): ``{source_id: dict}``.

        Sources without spectra are left out. Each dict has ``flux``, ``err`` (epochs x pixels), ``time`` (JD(TCB) -
        2455197.5), ``transit``, ``contaminated`` and ``nccd``.
        """
        out, missing = {}, []
        for sid in np.unique(np.asarray(source_ids, dtype=np.int64)):
            f = self._cache_file(sid)
            if f is not None and f.exists():
                try:
                    with np.load(f) as z:
                        out[int(sid)] = {k: z[k] for k in z.files}
                    continue
                except (OSError, ValueError):
                    pass
            missing.append(int(sid))
        if missing:
            if progress:
                progress(f"reading {len(missing)} source(s) from {self.data_dir.name}")
            table = self._fetch_table(missing)
            for sid in missing:
                arrays = self._to_arrays(table, sid) if table.num_rows else None
                if arrays is None:
                    continue
                out[sid] = arrays
                f = self._cache_file(sid)
                if f is not None:
                    try:
                        f.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(f, **arrays)
                    except OSError:
                        pass
        return out

    def spectra(self, source_id, skip_contaminated=True, min_pixels=100, rv_applied=0.0, arrays=None):
        """The epoch spectra of one source as a list of :class:`Spectrum`, sorted by time (BJD TDB in ``time``).

        Epochs flagged ``is_contaminated`` (unless ``skip_contaminated`` is False) and those with fewer than
        ``min_pixels`` valid pixels are left out. Pixels with a non-finite or non-positive error are blanked.
        ``arrays`` may be the dict from :meth:`fetch` (to read many sources at once).
        """
        a = arrays if arrays is not None else self.fetch([source_id]).get(int(source_id))
        if a is None:
            return []
        n = a["flux"].shape[1]
        wave = rvs_wavelengths(n, self.wave0, self.step)
        out = []
        for i in np.argsort(a["time"]):
            if skip_contaminated and a["contaminated"][i]:
                continue
            flux, err = a["flux"][i].astype(float), a["err"][i].astype(float)
            bad = ~(np.isfinite(flux) & np.isfinite(err) & (err > 0))
            flux[bad], err[bad] = np.nan, np.nan
            if (~bad).sum() < min_pixels:
                continue
            bjd = float(tcb_to_tdb(a["time"][i] + JD_TCB_ORIGIN))
            out.append(Spectrum(wave, flux, err, bjd, f"{int(source_id)}_{int(a['transit'][i])}", rv_applied,
                                dict(transit_id=int(a["transit"][i]), contaminated=bool(a["contaminated"][i]),
                                     combined_ccds=int(a["nccd"][i]), source_id=int(source_id))))
        return out
