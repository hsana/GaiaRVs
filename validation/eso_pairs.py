"""Find ESO RVs (RV_results_autoClaude) taken close in time to Gaia DR4 RVS epochs. Usage: python eso_pairs.py OUTDIR"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
from gaiarvs.dr4 import RvsArchive
R = "/STER/GaiaBH/archive/RV_results_autoClaude/"
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
e = pd.concat([pd.read_csv(R + f"{d}/rv_epochs.csv").assign(sample=d) for d in ("high_prob", "bright_ob")])
e = e[np.isfinite(e.rv)].copy(); e["jd"] = e.mjd + 2400000.5
e = e[np.isfinite(e.source_id)].copy(); e["source_id"] = e.source_id.astype("int64")
a = RvsArchive()
cnt = a.epoch_counts(sorted(set(e.source_id)))
ids = [s for s, n in cnt.items() if n]
e = e[e.source_id.isin(ids)]
e.to_csv(out / "eso_rvs.csv", index=False)
print(len(ids), "stars with ESO RVs and RVS epochs;", len(e), "ESO epochs")
for s, g in e.groupby("source_id"):
    print(s, g.star.iloc[0], dict(g.instrument.value_counts()), "ESO", round(g.jd.min()), "-", round(g.jd.max()))
