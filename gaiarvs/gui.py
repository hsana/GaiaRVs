"""Graphical interface: a table of targets; click a star to analyse all its Gaia DR4 RVS epoch spectra and open
diagnostic windows (velocities against time and phase, the fit of each epoch, the dynamic spectrum, the table of
epochs); a batch dialog analyses many stars and writes tables and plots.

Run with ``gaiarvs-gui [--targets list.csv] [--data golden_sample_folder]``. Uses Tk (part of Python) and matplotlib.
"""

import argparse
import os
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from .dr4 import DEFAULT_TARGETS, GOLDEN_ROOT, RvsArchive, read_targets
from .dr4_cli import periods_from
from .plots import dynamic_spectrum_figure, epoch_figure, rv_curve_figure
from .star import analyse_star, run_batch
from .store import has_analysis, load_analysis, save_analysis, saved_summaries, star_dir

__all__ = ["App", "main"]

COLUMNS = (("source_id", "source_id", 160), ("g", "G", 55), ("period", "P (d)", 70), ("nobs", "n_obs", 55),
           ("epochs", "RVS epochs", 80), ("rv", "mean RV", 75), ("std", "scatter", 65), ("chi2", "chi2/dof", 80),
           ("saved", "saved", 50))
ABSOLUTE_NOTE = ("Note: the absolute velocity of broad Paschen lines depends on the profile model by tens of km/s; "
                 "use the changes from epoch to epoch.")


def ask_choice(parent, title, text, buttons):
    """A modal question with one button per ``(label, value)``; returns the value of the button pressed (None if the window is closed)."""
    win = tk.Toplevel(parent)
    win.title(title)
    win.transient(parent)
    result = {"value": None}
    ttk.Label(win, text=text, justify="left", wraplength=480).pack(padx=14, pady=(14, 8))
    bar = ttk.Frame(win)
    bar.pack(pady=(0, 12))

    def pick(value):
        result["value"] = value
        win.destroy()
    for label, value in buttons:
        ttk.Button(bar, text=label, command=lambda v=value: pick(v)).pack(side="left", padx=5)
    win.update_idletasks()
    try:
        win.grab_set()
    except tk.TclError:
        pass
    parent.wait_window(win)
    return result["value"]


class _FigWindow(tk.Toplevel):
    """A window with a matplotlib figure and its toolbar (zoom, pan, save)."""
    kind = "figure"
    figsize = (10, 5)

    def __init__(self, app, an):
        super().__init__(app)
        self.app, self.an = app, an
        self.title(f"{self.kind} - Gaia DR4 {an.source_id}")
        self.top = ttk.Frame(self)
        self.top.pack(fill="x")
        self.fig = Figure(figsize=self.figsize)
        self.canvas = FigureCanvasTkAgg(self.fig, self)
        NavigationToolbar2Tk(self.canvas, self).update()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.build()
        self.draw()

    def build(self):
        """Controls above the figure (subclasses)."""

    def draw(self):
        """Redraw the figure (subclasses)."""
        raise NotImplementedError

    def update_analysis(self, an):
        """Show a new analysis of the same star."""
        self.an = an
        self.draw()

    def close(self):
        self.app.windows.pop((self.an.source_id, self.kind), None)
        self.destroy()


class RVCurveWindow(_FigWindow):
    """Velocity against time and phase; click a point to see the fit of that epoch."""
    kind = "RV curve"
    figsize = (11, 4.8)

    def build(self):
        self.selected = None
        self.canvas.mpl_connect("pick_event", self._pick)
        ttk.Label(self.top, text="Click a point to open the fit of that epoch. Orange: epochs flagged weak, flat, ambiguous, edge or noisy (left out of the mean). "
                  + ABSOLUTE_NOTE, wraplength=900, foreground="gray30").pack(anchor="w", padx=6)

    def draw(self):
        rv_curve_figure(self.an, self.fig, selected=self.selected)
        self.canvas.draw_idle()

    def _pick(self, event):
        if len(event.ind):
            self.selected = int(event.ind[0])
            self.app.select_epoch(self.an.source_id, self.selected)
            self.draw()


class EpochWindow(_FigWindow):
    """The fit of one epoch, with previous/next buttons."""
    kind = "Epoch fit"
    figsize = (11, 5.5)

    def build(self):
        self.i = tk.IntVar(value=len(self.an.results) // 2)
        ttk.Button(self.top, text="◀ previous", command=lambda: self.select(self.i.get() - 1)).pack(side="left", padx=4, pady=3)
        self.spin = ttk.Spinbox(self.top, from_=0, to=max(len(self.an.results) - 1, 0), textvariable=self.i, width=5,
                                command=lambda: self.select(self.i.get()))
        self.spin.pack(side="left")
        ttk.Button(self.top, text="next ▶", command=lambda: self.select(self.i.get() + 1)).pack(side="left", padx=4)
        self.info = ttk.Label(self.top, text="")
        self.info.pack(side="left", padx=10)
        self.spin.bind("<Return>", lambda e: self.select(self.i.get()))

    def select(self, i):
        n = len(self.an.results)
        if n:
            self.i.set(int(min(max(int(i), 0), n - 1)))
            self.draw()

    def draw(self):
        n = len(self.an.results)
        self.spin.configure(to=max(n - 1, 0))
        i = min(max(self.i.get(), 0), max(n - 1, 0))
        epoch_figure(self.an, i, self.fig)
        self.canvas.draw_idle()
        if n:
            row = self.an.table[i]
            self.info.configure(text=f"epoch {i + 1}/{n}   BJD {row['time']:.4f}   flags: {row['flags'] or 'none'}")


class DynamicWindow(_FigWindow):
    """All epochs as an image, with the lines at the measured velocities."""
    kind = "Dynamic spectrum"
    figsize = (11, 6)

    def draw(self):
        dynamic_spectrum_figure(self.an, self.fig)
        self.canvas.draw_idle()


class EpochTableWindow(tk.Toplevel):
    """The epochs of a star as a table; selecting a row shows its fit."""
    kind = "Epoch table"

    def __init__(self, app, an):
        super().__init__(app)
        self.app, self.an = app, an
        self.title(f"Epoch table - Gaia DR4 {an.source_id}")
        self.geometry("760x420")
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        ttk.Button(bar, text="Save CSV…", command=self.save).pack(side="left", padx=4, pady=3)
        cols = ("n", "time", "rv", "err", "sig", "chi2", "flags")
        self.tree = ttk.Treeview(self, columns=cols, show="headings", selectmode="browse")
        for c, h, w in (("n", "#", 40), ("time", "BJD(TDB)", 130), ("rv", "RV (km/s)", 80), ("err", "± err", 70),
                        ("sig", "signif.", 65), ("chi2", "chi2/dof", 70), ("flags", "flags", 160)):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="e" if c != "flags" else "w")
        sb = ttk.Scrollbar(self, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._select)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.fill()

    def fill(self):
        self.tree.delete(*self.tree.get_children())
        for i, r in enumerate(self.an.table):
            self.tree.insert("", "end", iid=str(i), values=(i + 1, f"{r['time']:.4f}", f"{r['rv']:.2f}", f"{r['rv_err']:.2f}",
                                                         f"{r['significance']:.1f}", f"{r['chi2red']:.2f}", r["flags"]))

    def update_analysis(self, an):
        """Show a new analysis of the same star."""
        self.an = an
        self.fill()

    def _select(self, _event):
        sel = self.tree.selection()
        if sel:
            self.app.select_epoch(self.an.source_id, int(sel[0]))

    def save(self):
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".csv", initialfile=f"{self.an.source_id}_epochs.csv")
        if path:
            self.an.table.write(path, format="ascii.csv", overwrite=True)

    def close(self):
        self.app.windows.pop((self.an.source_id, self.kind), None)
        self.destroy()


class BatchResultsWindow(tk.Toplevel):
    """Per-star results of a batch; double-click a star to analyse it and open its diagnostics."""

    def __init__(self, app, summary, out):
        super().__init__(app)
        self.app = app
        self.title(f"Batch results - {out}")
        self.geometry("900x480")
        ttk.Label(self, text=f"Tables and plots are in {out}. Double-click a star to open its diagnostics.").pack(anchor="w", padx=6, pady=3)
        cols = ("sid", "n", "used", "rv", "std", "err", "chi2", "p")
        self.tree = ttk.Treeview(self, columns=cols, show="headings")
        for c, h, w in (("sid", "source_id", 160), ("n", "epochs", 60), ("used", "used", 60), ("rv", "mean RV", 80),
                        ("std", "scatter", 70), ("err", "median err", 80), ("chi2", "chi2/dof", 90), ("p", "p(constant)", 90)):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="e")
        sb = ttk.Scrollbar(self, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)

        def g(r, k, fmt):
            try:
                v = float(r[k])
                return fmt.format(v) if np.isfinite(v) else ""
            except (KeyError, ValueError, TypeError):
                return ""
        for r in summary:
            n = g(r, "n_epochs", "{:.0f}")
            self.tree.insert("", "end", iid=str(int(r["source_id"])), values=(
                int(r["source_id"]), n, g(r, "n_used", "{:.0f}"), g(r, "rv_mean", "{:.1f}"), g(r, "rv_std", "{:.1f}"),
                g(r, "median_err", "{:.1f}"), (g(r, "chi2_const", "{:.0f}") + "/" + g(r, "dof", "{:.0f}")) if g(r, "dof", "{:.0f}") else "",
                g(r, "p_const", "{:.2g}")))
        self.tree.bind("<Double-1>", self._open)

    def _open(self, _event):
        sel = self.tree.selection()
        if sel:
            self.app.analyse(int(sel[0]), existing="show")


class BatchDialog(tk.Toplevel):
    """Choose the stars and the output folder, run the batch with progress, cancel if needed."""

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("Batch analysis")
        self.geometry("640x470")
        self.scope = tk.StringVar(value="with")
        self.out = app.v_out                                  # the results folder of the main window
        self.workers = tk.IntVar(value=max(1, min(4, (os.cpu_count() or 2) // 2)))
        self.plots = tk.BooleanVar(value=True)
        f = ttk.LabelFrame(self, text="Stars")
        f.pack(fill="x", padx=8, pady=6)
        for val, text in (("selected", "the stars selected in the table"), ("shown", "all stars shown in the table (after the filter)"),
                          ("with", "all stars of the list that have RVS epoch spectra")):
            ttk.Radiobutton(f, text=text, value=val, variable=self.scope).pack(anchor="w", padx=6)
        g = ttk.Frame(self)
        g.pack(fill="x", padx=8)
        ttk.Label(g, text="Output folder").grid(row=0, column=0, sticky="w")
        ttk.Entry(g, textvariable=self.out, width=50).grid(row=0, column=1, padx=4)
        ttk.Button(g, text="Browse…", command=lambda: self.out.set(filedialog.askdirectory(parent=self) or self.out.get())).grid(row=0, column=2)
        ttk.Label(g, text="Parallel processes").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Spinbox(g, from_=1, to=16, textvariable=self.workers, width=5).grid(row=1, column=1, sticky="w", padx=4)
        ttk.Checkbutton(g, text="save diagnostic plots (PNG) for every star", variable=self.plots).grid(row=2, column=0, columnspan=3, sticky="w")
        ttk.Label(self, text="Method and options are those of the main window. Output: rvs_epochs.csv, rvs_summary.csv, plots/.",
                  foreground="gray30", wraplength=600).pack(anchor="w", padx=8, pady=4)
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=8, pady=4)
        self.start_btn = ttk.Button(bar, text="Start", command=self.start)
        self.start_btn.pack(side="left")
        self.cancel_btn = ttk.Button(bar, text="Cancel", command=self.cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=6)
        self.bar = ttk.Progressbar(self, maximum=1.0)
        self.bar.pack(fill="x", padx=8)
        self.log = tk.Text(self, height=10, state="disabled")
        self.log.pack(fill="both", expand=True, padx=8, pady=6)
        self.cancel_event = threading.Event()
        self.protocol("WM_DELETE_WINDOW", self.close)

    def write(self, msg):
        self.log.configure(state="normal")
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def start(self):
        try:
            archive = self.app.ensure_archive()
        except Exception as ex:
            messagebox.showerror("Data", str(ex), parent=self)
            return
        ids = self.app.ids_for(self.scope.get())
        if not ids:
            messagebox.showinfo("Batch", "No star to analyse.", parent=self)
            return
        opts = self.app.options()
        skip = opts.pop("skip_contaminated")
        periods = periods_from(self.app.targets)
        out, workers, plots = self.out.get(), int(self.workers.get()), bool(self.plots.get())
        existing = [i for i in ids if has_analysis(out, i)]
        skip_existing = False
        if existing:
            choice = self.app.ask_existing_batch(len(existing), len(ids), out)
            if choice is None:
                return
            skip_existing = choice == "skip"
        self.cancel_event.clear()
        self.start_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.write(f"{len(ids)} star(s), {workers} process(es), output in {out}")

        def progress(msg, frac):
            self.app.queue.put(lambda: (self.write(msg), self.bar.configure(value=frac)))

        def job():
            return run_batch(ids, archive, out, periods=periods, workers=workers, save_plots=plots, progress=progress,
                             cancel=self.cancel_event, skip_contaminated=skip, skip_existing=skip_existing, **opts)

        def done(result):
            self.start_btn.configure(state="normal")
            self.cancel_btn.configure(state="disabled")
            summary, _ = result
            self.app.reload_saved()
            if len(summary):
                BatchResultsWindow(self.app, summary, out)

        def failed(ex):
            self.start_btn.configure(state="normal")
            self.cancel_btn.configure(state="disabled")
            self.write(f"error: {ex}")

        self.app.work(job, done, failed)

    def cancel(self):
        self.cancel_event.set()
        self.write("cancelling after the stars under way…")

    def close(self):
        self.cancel_event.set()
        self.destroy()


class App(tk.Tk):
    """Main window: target table, options, analysis and batch buttons.

    Parameters
    ----------
    targets : path or None
        CSV with a ``source_id`` column (and optionally ``g_mag``, ``P_days``, ``n_obs``).
    data : path
        Gaia DR4 golden-sample folder.
    archive : RvsArchive, optional
        A reader to use instead of building one from ``data`` (for tests).
    """

    def __init__(self, targets=None, data=GOLDEN_ROOT, archive=None):
        super().__init__()
        self.title("GaiaRVs: hot-star radial velocities from Gaia DR4 RVS epoch spectra")
        self.geometry("1020x640")
        self.archive, self.targets = archive, None
        self.analyses, self.windows, self.summaries = {}, {}, {}
        self.queue = queue.Queue()
        self.v_targets, self.v_data = tk.StringVar(value=str(targets or "")), tk.StringVar(value=str(data))
        self.v_method, self.v_vmin, self.v_vmax = tk.StringVar(value="fit"), tk.DoubleVar(value=-400.0), tk.DoubleVar(value=400.0)
        self.v_applied = tk.DoubleVar(value=0.0)
        self.v_out = tk.StringVar(value=str(Path.home() / "gaiarvs_output"))
        self.saved = set()
        self.v_skipc, self.v_consistent, self.v_filter = tk.BooleanVar(value=True), tk.BooleanVar(value=True), tk.StringVar()
        self.v_status = tk.StringVar(value="Select a star and press 'Analyse' (or double-click it).")
        self._sort_state = {}
        self._build()
        self.v_filter.trace_add("write", lambda *a: self.refresh_table())
        self.after(100, self._poll)
        if targets:
            self.load_targets()

    # -- layout --------------------------------------------------------------------------
    def _build(self):
        f = ttk.LabelFrame(self, text="Data")
        f.pack(fill="x", padx=8, pady=(8, 2))
        for r, (lab, var, cmd) in enumerate((("Target list (CSV)", self.v_targets, self._browse_targets),
                                             ("Gaia DR4 golden_sample folder", self.v_data, self._browse_data))):
            ttk.Label(f, text=lab).grid(row=r, column=0, sticky="w", padx=4)
            ttk.Entry(f, textvariable=var, width=70).grid(row=r, column=1, padx=4, pady=1, sticky="we")
            ttk.Button(f, text="Browse…", command=cmd).grid(row=r, column=2, padx=2)
        ttk.Label(f, text="Results folder (saved analyses)").grid(row=2, column=0, sticky="w", padx=4)
        ttk.Entry(f, textvariable=self.v_out, width=70).grid(row=2, column=1, padx=4, pady=1, sticky="we")
        ttk.Button(f, text="Browse…", command=self._browse_out).grid(row=2, column=2, padx=2)
        ttk.Button(f, text="Load list", command=self.load_targets).grid(row=0, column=3, padx=4)
        f.columnconfigure(1, weight=1)

        o = ttk.LabelFrame(self, text="Measurement")
        o.pack(fill="x", padx=8, pady=2)
        ttk.Label(o, text="Method").pack(side="left", padx=(6, 2))
        ttk.Combobox(o, textvariable=self.v_method, values=("fit", "ccf"), width=5, state="readonly").pack(side="left")
        ttk.Label(o, text="  v range (km/s)").pack(side="left")
        ttk.Entry(o, textvariable=self.v_vmin, width=6).pack(side="left")
        ttk.Entry(o, textvariable=self.v_vmax, width=6).pack(side="left", padx=2)
        ttk.Label(o, text="  frame shift already applied (km/s)").pack(side="left")
        ttk.Entry(o, textvariable=self.v_applied, width=6).pack(side="left")
        ttk.Checkbutton(o, text="skip contaminated", variable=self.v_skipc).pack(side="left", padx=8)
        ttk.Checkbutton(o, text="common line widths", variable=self.v_consistent).pack(side="left")

        b = ttk.Frame(self)
        b.pack(fill="x", padx=8, pady=4)
        ttk.Button(b, text="Analyse selected star", command=self.analyse).pack(side="left")
        ttk.Button(b, text="Batch…", command=lambda: BatchDialog(self)).pack(side="left", padx=6)
        ttk.Label(b, text="   Filter").pack(side="left")
        ttk.Entry(b, textvariable=self.v_filter, width=22).pack(side="left", padx=2)
        self.progress = ttk.Progressbar(b, mode="indeterminate", length=120)
        self.progress.pack(side="right")

        t = ttk.Frame(self)
        t.pack(fill="both", expand=True, padx=8)
        self.tree = ttk.Treeview(t, columns=[c[0] for c in COLUMNS], show="headings", selectmode="extended")
        for key, head, w in COLUMNS:
            self.tree.heading(key, text=head, command=lambda k=key: self.sort_by(k))
            self.tree.column(key, width=w, anchor="e")
        sb = ttk.Scrollbar(t, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<Double-1>", lambda e: self.analyse())
        ttk.Label(self, textvariable=self.v_status, anchor="w", relief="sunken").pack(fill="x", side="bottom")

    def _browse_targets(self):
        p = filedialog.askopenfilename(parent=self, filetypes=[("CSV", "*.csv"), ("all", "*")])
        if p:
            self.v_targets.set(p)
            self.load_targets()

    def _browse_out(self):
        p = filedialog.askdirectory(parent=self, mustexist=False)
        if p:
            self.v_out.set(p)
            self.reload_saved()

    def _browse_data(self):
        p = filedialog.askdirectory(parent=self)
        if p:
            self.v_data.set(p)
            self.archive = None

    # -- helpers ---------------------------------------------------------------------------
    def status(self, msg):
        """Show a message in the status bar."""
        self.v_status.set(msg)

    def work(self, fn, done, failed=None):
        """Run ``fn()`` in a thread, then ``done(result)`` (or ``failed(exception)``) in the interface thread."""
        self.progress.start(12)

        def run():
            try:
                res = fn()
                self.queue.put(lambda: (self.progress.stop(), done(res)))
            except Exception as ex:  # reported in the window
                self.queue.put(lambda ex=ex: (self.progress.stop(), (failed or self._error)(ex)))
        threading.Thread(target=run, daemon=True).start()

    def _error(self, ex):
        self.status(f"error: {ex}")
        messagebox.showerror("GaiaRVs", str(ex), parent=self)

    def _poll(self):
        try:
            while True:
                self.queue.get_nowait()()
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def ensure_archive(self):
        """The reader of the data folder (created on first use)."""
        if self.archive is None:
            self.archive = RvsArchive(self.v_data.get())
        return self.archive

    def options(self):
        """Measurement options of the main window, as keyword arguments of :func:`analyse_star` (plus ``skip_contaminated``)."""
        return dict(method=self.v_method.get(), vrange=(float(self.v_vmin.get()), float(self.v_vmax.get())),
                    rv_applied=float(self.v_applied.get()), skip_contaminated=bool(self.v_skipc.get()),
                    consistent_widths=bool(self.v_consistent.get()))

    # -- target table ------------------------------------------------------------------------
    def load_targets(self):
        """Read the target list and fill the table; the numbers of RVS epochs follow from the index in the background."""
        path = self.v_targets.get().strip()
        if not path:
            return
        try:
            self.targets = read_targets(path)
        except Exception as ex:
            self._error(ex)
            return
        self.counts = {}
        self.reload_saved(refresh=False)
        self.refresh_table()
        self.status(f"{len(self.targets)} targets read from {path}; looking up the RVS epochs…")
        ids = [int(s) for s in self.targets["source_id"]]
        try:
            archive = self.ensure_archive()          # reads the widgets: here, not in the thread
        except Exception as ex:
            self._error(ex)
            return

        def job():
            return archive.epoch_counts(ids)

        def done(counts):
            self.counts = counts
            self.refresh_table()
            n = sum(v > 0 for v in counts.values())
            self.status(f"{len(ids)} targets, {n} with RVS epoch spectra. Select a star and press 'Analyse'.")

        self.work(job, done, lambda ex: self.status(f"could not read the index: {ex}"))

    def _row_values(self, i):
        t = self.targets
        sid = int(t["source_id"][i])

        def col(name, fmt):
            try:
                v = float(t[name][i])
                return fmt.format(v) if np.isfinite(v) else ""
            except (KeyError, ValueError, TypeError):
                return ""
        s = self.summaries.get(sid)
        rv = std = chi = ""
        if s and np.isfinite(s.get("rv_mean", np.nan)):
            rv, std = f"{s['rv_mean']:.1f}", f"{s['rv_std']:.1f}"
            chi = f"{s['chi2_const']:.0f}/{s['dof']}"
        n = getattr(self, "counts", {}).get(sid)
        return (sid, col("g_mag", "{:.2f}"), col("P_days", "{:.2f}"), col("n_obs", "{:.0f}"), "" if n is None else n, rv, std, chi,
                "✓" if sid in self.saved else "")

    def refresh_table(self):
        """Redraw the table (after loading, filtering or a new result)."""
        if self.targets is None:
            return
        keep = {int(i) for i in self.tree.selection()}
        flt = self.v_filter.get().strip()
        self.tree.delete(*self.tree.get_children())
        for i in range(len(self.targets)):
            vals = self._row_values(i)
            if flt and flt not in str(vals[0]):
                continue
            self.tree.insert("", "end", iid=str(vals[0]), values=vals)
        for k in keep:
            if self.tree.exists(str(k)):
                self.tree.selection_add(str(k))

    def sort_by(self, key):
        """Sort the table by a column (click again to reverse)."""
        j = [c[0] for c in COLUMNS].index(key)
        rev = self._sort_state.get(key, False)

        def val(iid):
            v = self.tree.item(iid, "values")[j]
            try:
                return (0, float(str(v).split("/")[0]))
            except ValueError:
                return (1, 0.0)
        items = sorted(self.tree.get_children(), key=val, reverse=rev)
        for pos, iid in enumerate(items):
            self.tree.move(iid, "", pos)
        self._sort_state[key] = not rev

    def ids_for(self, scope):
        """Source ids for the batch dialog: ``selected``, ``shown`` or ``with`` (RVS epochs)."""
        if scope == "selected":
            return [int(i) for i in self.tree.selection()]
        if scope == "shown":
            return [int(i) for i in self.tree.get_children()]
        counts = getattr(self, "counts", {})
        return [int(s) for s in (self.targets["source_id"] if self.targets is not None else []) if counts.get(int(s), 1) > 0]

    def reload_saved(self, refresh=True):
        """Look in the results folder for saved analyses; the table then shows their summaries and a check mark."""
        found = saved_summaries(self.v_out.get()) if self.v_out.get().strip() else {}
        self.saved = set(found)
        for sid, info in found.items():
            self.summaries[sid] = info["summary"]
        if refresh:
            self.refresh_table()

    def period_of(self, sid):
        """Catalogued period (d) of a star, or NaN."""
        return periods_from(self.targets).get(int(sid), np.nan)

    # -- analysis ------------------------------------------------------------------------------
    def do_analysis(self, sid, opts=None, archive=None, out=None):
        """Read the epochs of ``sid`` and measure them (blocking; the button runs it in a thread, with ``opts`` and
        ``archive`` taken from the widgets beforehand, since Tk must only be used from the main thread)."""
        opts = dict(opts) if opts is not None else self.options()
        archive = archive or self.ensure_archive()
        skip = opts.pop("skip_contaminated")
        rv_applied = opts.pop("rv_applied")
        spectra = archive.spectra(int(sid), skip_contaminated=skip, rv_applied=rv_applied)
        if not spectra:
            raise LookupError(f"no usable RVS epoch spectrum for {sid}")
        an = analyse_star(int(sid), spectra, period=self.period_of(sid), **opts)
        if out:
            save_analysis(an, out)                  # results survive the session
        return an

    def ask_overwrite(self, sid, info):
        """Ask what to do when a star that has saved results is analysed again: ``"overwrite"``, ``"show"`` or None (cancel)."""
        s, o = info["summary"], info.get("options", {})
        text = (f"Gaia DR4 {sid} was already analysed ({info['saved'].replace('T', ' ')}): {s.get('n_used', 0)}/{s.get('n_epochs', 0)} epochs, "
                f"method {o.get('method', '?')}.\n\nRe-analyse it with the current options and overwrite the saved results, or only "
                "show the diagnostic plots of the existing results?")
        return ask_choice(self, "Existing results", text, [("Show existing results", "show"), ("Re-analyse and overwrite", "overwrite"),
                                                         ("Cancel", None)])

    def ask_existing_batch(self, n_existing, n_total, out):
        """Ask what a batch does with the stars that already have saved results: ``"overwrite"``, ``"skip"`` or None (cancel)."""
        text = (f"{n_existing} of the {n_total} stars already have results in {out}.\n\nKeep them (only analyse the others), or "
                "re-analyse everything and overwrite?")
        return ask_choice(self, "Existing results", text, [("Keep existing", "skip"), ("Overwrite all", "overwrite"), ("Cancel", None)])

    def analyse(self, sid=None, existing="ask"):
        """Analyse the selected star (or ``sid``) in a thread and open the diagnostic windows.

        If results of the star are saved, ``existing`` decides: ``"ask"`` (a dialog: show them or overwrite them), ``"show"``
        (only plot the saved results), ``"overwrite"``.
        """
        if sid is None:
            sel = self.tree.selection()
            if not sel:
                messagebox.showinfo("GaiaRVs", "Select a star in the table first.", parent=self)
                return
            sid = int(sel[0])
        out = self.v_out.get().strip() or None
        if out and existing != "overwrite" and has_analysis(out, sid):
            choice = existing if existing == "show" else self.ask_overwrite(sid, saved_summaries_one(out, sid))
            if choice is None:
                return
            if choice == "show":
                an = load_analysis(out, sid)
                if an is not None:
                    self.status(f"{sid}: showing the results saved in {star_dir(out, sid)}")
                    self.show_analysis(an)
                    return
        try:
            opts, archive = self.options(), self.ensure_archive()
        except Exception as ex:
            self._error(ex)
            return
        self.status(f"Analysing {sid}: reading the spectra and fitting every epoch (typically 10-60 s)…")
        self.work(lambda: self.do_analysis(sid, opts, archive, out), self.show_analysis)

    def show_analysis(self, an):
        """Store an analysis, update the table and open (or refresh) the diagnostic windows of the star."""
        self.analyses[an.source_id] = an
        self.summaries[an.source_id] = an.summary
        out = self.v_out.get().strip()
        if out and has_analysis(out, an.source_id):
            self.saved.add(an.source_id)
        self.refresh_table()
        s = an.summary
        self.status(f"{an.source_id}: {s['n_used']}/{s['n_epochs']} epochs, mean RV {s['rv_mean']:.1f} ± {s['rv_mean_err']:.1f} km/s, "
                    f"scatter {s['rv_std']:.1f} km/s (median error {s['median_err']:.1f}), p(constant) = {s['p_const']:.2g}")
        for cls in (RVCurveWindow, EpochWindow, DynamicWindow, EpochTableWindow):
            self.open_window(cls, an)

    def open_window(self, cls, an):
        """Open the window of kind ``cls`` for the star, or update it if it exists."""
        key = (an.source_id, cls.kind)
        w = self.windows.get(key)
        if w is not None and w.winfo_exists():
            w.update_analysis(an)
            w.lift()
        else:
            self.windows[key] = cls(self, an)
        return self.windows[key]

    def select_epoch(self, sid, i):
        """Show the fit of epoch ``i`` of a star in its epoch-fit window."""
        an = self.analyses.get(int(sid))
        if an is None:
            return
        w = self.open_window(EpochWindow, an)
        w.select(i)


def saved_summaries_one(out, sid):
    """The saved info (summary, options, date) of one star."""
    import json
    return json.loads((star_dir(out, sid) / "summary.json").read_text())


def main(argv=None):
    """Entry point of the ``gaiarvs-gui`` command."""
    p = argparse.ArgumentParser(prog="gaiarvs-gui", description="GUI for the radial velocities of stars from Gaia DR4 RVS epoch spectra.")
    p.add_argument("--targets", default=DEFAULT_TARGETS if Path(DEFAULT_TARGETS).exists() else None, help="CSV with a source_id column")
    p.add_argument("--data", default=GOLDEN_ROOT, help="Gaia DR4 golden_sample folder")
    args = p.parse_args(argv)
    App(args.targets, args.data).mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
