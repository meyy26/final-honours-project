import glob, os, sys, itertools, warnings
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import config

warnings.filterwarnings("ignore")
NF = int(sys.argv[1]) if len(sys.argv) > 1 else 1
D = f"{config.V4_SCORES_DIR}/shap"
CH = config.CHANNELS
CHAINS = {"left temporal": ["FP1-F7", "F7-T7", "T7-P7", "P7-O1"], "left parasagittal": ["FP1-F3", "F3-C3", "C3-P3", "P3-O1"],
          "right parasagittal": ["FP2-F4", "F4-C4", "C4-P4", "P4-O2"], "right temporal": ["FP2-F8", "F8-T8", "T8-P8", "P8-O2"],
          "midline": ["FZ-CZ", "CZ-PZ"]}
ARTE = [i for i, c in enumerate(CH) if set(c.split("-")) & {"FP1", "FP2", "F7", "F8", "T7", "T8"}]   # heuristic: eye/jaw-muscle prone

def collect(shuffle):
    rec = {}
    for f in sorted(glob.glob(f"{D}/chb*_n{NF}_s*.npz")):
        base = os.path.basename(f)[:-4]
        if base.endswith("_shuffle") != shuffle:
            continue
        P, seed = base.split("_")[0], int(base.split("_")[2][1:])
        d = np.load(f)
        sv, xs = d["sv"], d["xs"]
        cors = np.array([np.corrcoef(xs[:, j], sv[:, j])[0, 1] if xs[:, j].std() > 0 and sv[:, j].std() > 0 else np.nan
                         for j in range(sv.shape[1])])
        rec.setdefault(P, {})[seed] = dict(absm=np.abs(sv).mean(0), cors=cors, auroc=float(d["auroc_k5"]),
                                           repro=float(d["repro_diff"]), fams=[str(x) for x in d["fams"]])
    return rec

def per_patient(rec):
    out = {}
    for P, seeds in rec.items():
        F = len(next(iter(seeds.values()))["fams"])
        A = [s["absm"] for s in seeds.values()]
        absm = np.mean(A, axis=0)
        tot = absm.sum()
        imp = absm.reshape(F, 18)
        ch = imp.sum(0) / tot
        out[P] = dict(absm=absm, total=tot, fam=imp.sum(1) / tot, chain=[ch[[CH.index(c) for c in cs]].sum() for cs in CHAINS.values()],
                      arte=ch[ARTE].sum(), cor=np.nanmean([s["cors"] for s in seeds.values()], axis=0).reshape(F, 18).mean(1),
                      seed_rho=np.mean([spearmanr(x, y)[0] for x, y in itertools.combinations(A, 2)]) if len(A) > 1 else np.nan,
                      auroc=np.mean([s["auroc"] for s in seeds.values()]), fams=next(iter(seeds.values()))["fams"],
                      repro=max(s["repro"] for s in seeds.values()))
    return out

real, shuf = per_patient(collect(False)), per_patient(collect(True))
if not real:
    raise SystemExit("no SHAP files found")
fams = next(iter(real.values()))["fams"]
print(f"N = {NF} fine-tune event(s) | {len(real)} patients | transfer_all | SHAP in log-odds of the unsmoothed window score\n")
bad = [P for P, r in real.items() if not (r["repro"] < 1e-3)]
print("patients whose model did NOT reproduce the saved scores (or had none to compare):", bad or "none", "\n")

def report(P_list, label):
    R = [real[p] for p in P_list]
    print(f"--- {label}: {len(R)} patients ---")
    t = pd.DataFrame({"share of |SHAP|": np.mean([r["fam"] for r in R], axis=0),
                      "mean corr(value, SHAP)": np.mean([r["cor"] for r in R], axis=0),
                      "patients with positive corr": [int(sum(r["cor"][i] > 0 for r in R)) for i in range(len(fams))]}, index=fams)
    print(t.round(3).to_string())
    c = pd.Series(np.mean([r["chain"] for r in R], axis=0), index=list(CHAINS), name="share of |SHAP|")
    c["(chain share if uniform)"] = np.nan
    print("\nchannel groups:\n" + c.round(3).to_string())
    print("share on 8 artefact-prone channels (uniform would be %.2f): %.3f" % (len(ARTE) / 18, np.mean([r["arte"] for r in R])))
    cols = pd.Series(np.mean([r["absm"] / r["total"] for r in R], axis=0), index=[f"{f}__{c}" for f in fams for c in CH])
    print("\ntop 8 individual columns (mean share):\n" + cols.sort_values(ascending=False).head(8).round(3).to_string())
    print()

report(sorted(real), "all development patients")
works = sorted(p for p, r in real.items() if r["auroc"] >= 0.7)
if works:
    report(works, "POST HOC subset: transfer_all test AUROC (k=5) >= 0.7, chosen after seeing results")

print("--- stability and the shuffled-label control ---")
for name, S in (("real labels", real), ("shuffled labels", shuf)):
    if not S:
        print(name, ": no files"); continue
    P_list = sorted(S)
    seed_rho = np.nanmean([S[p]["seed_rho"] for p in P_list])
    pat_rho = np.nanmean([spearmanr(S[a]["absm"], S[b]["absm"])[0] for a, b in itertools.combinations(P_list, 2)])
    print(f"{name}: mean total |SHAP| per window {np.mean([S[p]['total'] for p in P_list]):.3f} | "
          f"rank agreement across seeds (Spearman) {seed_rho:.2f} | across patients {pat_rho:.2f}")
print("\nper patient: test AUROC (k=5), family shares, seed agreement")
print(pd.DataFrame({p: dict(auroc=r["auroc"], seed_rho=r["seed_rho"], **dict(zip(fams, r["fam"]))) for p, r in real.items()}).T.round(3).to_string())
