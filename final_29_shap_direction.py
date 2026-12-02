import sys, glob, os
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import config

N = sys.argv[1]
files = [f for f in sorted(glob.glob(f"{config.V4_SCORES_DIR}/shap/*_n{N}_s*.npz"))
         if "_shuffle" not in f]
assert files, "no real SHAP files found for this N"

def colcorr(A, B):
    A = A - A.mean(0); B = B - B.mean(0)
    den = np.sqrt((A ** 2).sum(0) * (B ** 2).sum(0))
    return (A * B).sum(0) / np.where(den == 0, np.nan, den)

rows = []
for f in files:
    z = np.load(f, allow_pickle=True)
    sv, xs, y = z["sv"], z["xs"], z["y"].astype(int)
    fams = [str(s) for s in z["fams"]]
    C = sv.shape[1] // len(fams)
    pat = os.path.basename(f).split("_")[0]
    seed = os.path.basename(f).split("_s")[1].split(".")[0].split("_")[0]
    for i, fam in enumerate(fams):
        S, X = sv[:, i*C:(i+1)*C], xs[:, i*C:(i+1)*C]
        r = colcorr(np.apply_along_axis(rankdata, 0, X), np.apply_along_axis(rankdata, 0, S))
        has_both = (y == 1).any() and (y == 0).any()
        d = (X[y == 1].mean(0) - X[y == 0].mean(0)) if has_both else np.full(C, np.nan)
        ok = ~np.isnan(r)
        rows.append(dict(patient=pat, seed=seed, family=fam,
                         model_dir=np.nanmean(r),
                         frac_chan_pos=(r[ok] > 0).mean() if ok.any() else np.nan,
                         data_dir=np.nanmean(d),
                         mean_abs_shap=np.abs(S).mean()))

df = pd.DataFrame(rows)
per = df.groupby(["patient", "family"]).mean(numeric_only=True)
out = f"{config.V4_RESULT_DIR}/shap_direction_n{N}.csv"
per.to_csv(out)

for m, title in [("model_dir", "model direction: Spearman(feature value, SHAP), mean over channels"),
                 ("data_dir", "data direction: mean feature value preictal minus interictal"),
                 ("frac_chan_pos", "fraction of channels with positive value-SHAP correlation"),
                 ("mean_abs_shap", "mean |SHAP| (importance)")]:
    t = per[m].unstack("family")
    print(f"\n{title}  (N={N}, mean over seeds)")
    print(t.round(3).to_string())
    if m in ("model_dir", "data_dir"):
        print("patients > 0:", (t > 0).sum().to_dict(), "of", len(t))
print("\nsaved", out)
