import sys, os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "4"
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import config
import final_lib

PATIENTS = sys.argv[1:] or ["chb01", "chb23", "chb16", "chb18"]   # good x2, poor x2 (development only)
FAMILIES = ["bandpower_gamma", "variance", "line_length"]
MAX_INTER_RATIO = 10
SEED = 0

def get_patient_data(p):
    fo, _ = final_lib._families()
    l = np.load(f"{final_lib.LAB}/{p}.npz")
    o = np.load(f"{final_lib.FEAT}/{p}.npz")
    w = np.load(f"{final_lib.WAV}/{p}.npz")
    src = {"o": (o["X"], o["family"]), "w": (w["X"], w["family"])}
    cols, names = [], []
    for fam in FAMILIES:
        a, fcol = src["o" if fam in fo else "w"]
        block = a[:, fcol == fam]
        cols.append(block)
        names += [f"{fam}|ch{i}" for i in range(block.shape[1])]
    X = np.hstack(cols).astype(np.float32)
    flat = (src["o"][0][:, src["o"][1] == "variance"] < -6).all(axis=1)
    keep = (l["y"] >= 0) & ~flat
    X, y = X[keep], l["y"][keep].astype(int)
    ev = np.where(y == 1, l["pre_id"][keep], -1)
    return X, names, y, ev

MAX_PRE, MAX_INTER = 600, 3000

def subsample(y, ev, rng):
    pre = np.where(y == 1)[0]
    if len(pre) > MAX_PRE:
        pre = np.sort(rng.choice(pre, MAX_PRE, replace=False))
    inter = np.where(y == 0)[0]
    k = min(len(inter), MAX_INTER, MAX_INTER_RATIO * len(pre))
    return np.sort(np.concatenate([pre, rng.choice(inter, k, replace=False)]))

def embed(X):
    return TSNE(n_components=2, perplexity=30, init="pca",
                random_state=SEED).fit_transform(X)

os.makedirs(f"{config.V4_RESULT_DIR}/figures", exist_ok=True)
rng = np.random.default_rng(SEED)
assert not set(PATIENTS) & set(config.LOCKED_PATIENTS), "do not plot locked patients"

fig, axes = plt.subplots(2 * len(PATIENTS), 4, figsize=(16, 7 * len(PATIENTS)))
for r, p in enumerate(PATIENTS):
    X, names, y, ev = get_patient_data(p)
    idx = subsample(y, ev, rng)
    X, y, ev = X[idx], y[idx], ev[idx]
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)               # per-patient z-score
    groups = {f: [i for i, n in enumerate(names) if n.startswith(f)] for f in FAMILIES}
    groups["all three"] = list(range(X.shape[1]))
    for c, (label, cols) in enumerate(groups.items()):
        Z = embed(X[:, cols])
        sil = silhouette_score(X[:, cols], y)             # original space, descriptive only
        ax = axes[2 * r, c]
        ax.scatter(*Z[y == 0].T, s=4, c="#9aa5b1", alpha=0.4, label="interictal")
        ax.scatter(*Z[y == 1].T, s=6, c="#d1495b", alpha=0.7, label="preictal")
        ax.set_title(f"{p}: {label} (silhouette {sil:.2f})", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        if c == 0:
            ax.legend(markerscale=3, fontsize=8)
        if label == "all three":
            ax2 = axes[2 * r + 1, c]
            ax2.scatter(*Z[ev < 0].T, s=4, c="#d0d5db", alpha=0.3)
            sc = ax2.scatter(*Z[ev >= 0].T, s=8, c=ev[ev >= 0], cmap="tab10")
            ax2.set_title(f"{p}: preictal windows by event", fontsize=10)
            ax2.set_xticks([]); ax2.set_yticks([])
    for c in range(3):
        axes[2 * r + 1, c].axis("off")
plt.tight_layout()
out = f"{config.V4_RESULT_DIR}/figures/tsne_features.png"
plt.savefig(out, dpi=200)
print("saved", out)
