import os, argparse, copy
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
import config
import final_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--features", default="bandpower_gamma,variance,line_length")
ap.add_argument("--patients", required=True, help="comma-separated development patients")
ap.add_argument("--n-ft", type=int, default=1)
ap.add_argument("--seeds", default=",".join(map(str, config.SEEDS)))
ap.add_argument("--ft-lr", type=float, default=config.FT_LR)
ap.add_argument("--ft-epochs", type=int, default=config.FT_EPOCHS)
ap.add_argument("--n-explain", type=int, default=100, help="windows per class to explain")
ap.add_argument("--n-background", type=int, default=30)
ap.add_argument("--nsamples", type=int, default=500)
ap.add_argument("--shuffle", action="store_true", help="sanity check: shuffle training and validation labels")
ap.add_argument("--ref-prefix", default="n3_", help="folder prefix of the saved v4 scores to check against")
a = ap.parse_args()

try:
    import shap
except ImportError:
    raise SystemExit("shap is not installed: run  pip install shap")

seeds = [int(s) for s in a.seeds.split(",")]
fams = L.resolve_features(a.features)
MINW, N = config.MIN_WINDOWS_PER_CLASS, a.n_ft
pool = L.dev_patients()
targets = [p for p in a.patients.split(",")]
bad = [p for p in targets if p not in pool]
if bad:
    raise SystemExit(f"{bad} are not development patients (locked, excluded or unusable)")
data = {p: L.load(p, fams, False) for p in pool}
if data[pool[0]][0].shape[1] != 18 * len(fams):
    raise SystemExit("this script assumes per-channel families (18 columns each)")
blocks = {p: L.event_blocks(data[p][1], data[p][2], data[p][4]) for p in pool}
out_dir = f"{config.V4_SCORES_DIR}/shap"
os.makedirs(out_dir, exist_ok=True)

def segment(P, ev):
    t, pid = data[P][2], data[P][3]
    s = np.r_[np.where(pid == ev)[0], blocks[P][ev]]
    return s[np.argsort(t[s], kind="stable")]

def near_mask(t_all, t_ref, buf):
    ts = np.sort(t_ref)
    i = np.searchsorted(ts, t_all)
    left = np.abs(t_all - ts[np.clip(i - 1, 0, len(ts) - 1)])
    right = np.abs(t_all - ts[np.clip(i, 0, len(ts) - 1)])
    return np.minimum(left, right) <= buf

def train_net(X, y, Xv, yv, seed, mu=None, sd=None, init=None, lr=1e-3, wd=0.01, epochs=40, epoch0=False):
    torch.manual_seed(seed)                                    # same procedure as final_22_transfer.py
    if mu is None:
        mu, sd = X.mean(0), X.std(0) + 1e-6
    prep = lambda Z: torch.tensor((Z - mu) / sd, dtype=torch.float32)
    Xt, yt, Xvt = prep(X), torch.tensor(y, dtype=torch.float32), prep(Xv)
    net = nn.Sequential(nn.Linear(X.shape[1], 16), nn.ReLU(), nn.Dropout(0.5), nn.Linear(16, 1))
    if init is not None:
        net.load_state_dict(init)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((y == 0).sum() / (y == 1).sum())))
    def val_auc():
        net.eval()
        with torch.no_grad():
            return roc_auc_score(yv, net(Xvt).squeeze(1).numpy())
    best, state, best_ep = (val_auc(), copy.deepcopy(net.state_dict()), 0) if epoch0 else (-1.0, None, epochs)
    for ep in range(epochs):
        net.train()
        for b in torch.randperm(len(yt)).split(256):
            opt.zero_grad(); loss_fn(net(Xt[b]).squeeze(1), yt[b]).backward(); opt.step()
        s = val_auc()
        if s > best:
            best, state, best_ep = s, copy.deepcopy(net.state_dict()), ep + 1
    net.load_state_dict(state); net.eval()
    return net, mu, sd, best_ep

def sh(y, seed, tag):                                          # label permutation for the sanity check
    return np.random.default_rng(seed * 7919 + tag).permutation(y) if a.shuffle else y

for seed in seeds:
    rng = np.random.default_rng(seed)
    parts = {}
    for p in pool:                                             # same sampling order as final_22_transfer.py
        X, y = data[p][0], data[p][1]
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        idx = np.r_[pos, rng.choice(neg, min(len(neg), config.NORMAL_TO_PRE_RATIO * len(pos)), replace=False)]
        parts[p] = (X[idx], y[idx])
    for P in targets:
        X, y, t, pid, ids = data[P]
        if len(ids) < N + 2:
            print(P, "skipped: needs", N + 2, "usable events"); continue
        twin = config.SAME_PERSON.get(P)
        cand = [p for p in pool if p != P and p != twin]
        order = [pool[(pool.index(P) + 1 + j) % len(pool)] for j in range(len(pool))]
        val_p = [p for p in order if p in cand][:3]
        tr_p = [p for p in cand if p not in val_p]
        Xp, yp = np.vstack([parts[p][0] for p in tr_p]), np.concatenate([parts[p][1] for p in tr_p])
        Xpv, ypv = np.vstack([parts[p][0] for p in val_p]), np.concatenate([parts[p][1] for p in val_p])
        net0, mu, sd, _ = train_net(Xp, sh(yp, seed, 1), Xpv, sh(ypv, seed, 2), seed)
        init = copy.deepcopy(net0.state_dict())

        ft_ids, va_id, te_ids = ids[:N], ids[N], ids[N + 1:]
        va = segment(P, va_id)
        tes = {e: segment(P, e) for e in te_ids}
        tes = {e: s for e, s in tes.items() if min((y[s] == 0).sum(), (y[s] == 1).sum()) >= MINW}
        if not tes or min((y[va] == 0).sum(), (y[va] == 1).sum()) < MINW:
            print(P, "skipped: too few validation/test windows"); continue
        ft = np.concatenate([segment(P, e) for e in ft_ids])
        ref = np.concatenate([va] + list(tes.values()))
        ft = ft[~near_mask(t[ft], t[ref], config.SPLIT_BUFFER_SEC)]
        pos, neg = ft[y[ft] == 1], ft[y[ft] == 0]
        if min(len(pos), len(neg)) < MINW:
            print(P, "skipped: too few fine-tune windows"); continue
        r2 = np.random.default_rng(1000 * seed + 10 * int(P[3:]) + N)
        idx = np.r_[pos, r2.choice(neg, min(len(neg), config.NORMAL_TO_PRE_RATIO * len(pos)), replace=False)]
        net, mu, sd, ep = train_net(X[idx], sh(y[idx], seed, 3), X[va], sh(y[va], seed, 4), seed, mu=mu, sd=sd,
                                    init=init, lr=a.ft_lr, epochs=a.ft_epochs, epoch0=True)

        Xs = ((X - mu) / sd).astype(np.float32)
        def f(Z):                                              # logit of the fine-tuned network
            with torch.no_grad():
                return net(torch.tensor(Z, dtype=torch.float32)).squeeze(1).numpy()
        # check: do we reproduce the evaluated model's saved scores, and what is its test AUROC (k = 5)?
        saved_f = f"{config.V4_SCORES_DIR}/{a.ref_prefix}{P}/{P}_n{N}_s{seed}.npz"
        saved = np.load(saved_f) if (os.path.exists(saved_f) and not a.shuffle) else None
        diffs, aucs = [], []
        for e, s in tes.items():
            ps = 1 / (1 + np.exp(-f(Xs[s])))
            aucs.append(roc_auc_score(y[s], L.smooth(ps, t[s], config.EVAL_K)))
            key = f"ps_transfer_all_ev{e}"
            if saved is not None and key in saved.files:
                diffs.append(float(np.abs(ps - saved[key]).max()))
        repro = max(diffs) if diffs else float("nan")

        ev_of = np.zeros(len(y), int)
        for e, s in tes.items():
            ev_of[s] = e
        allte = np.concatenate(list(tes.values()))
        rx = np.random.default_rng(seed + 12345)
        pre_i, int_i = allte[y[allte] == 1], allte[y[allte] == 0]
        sel = np.r_[rx.choice(pre_i, min(a.n_explain, len(pre_i)), replace=False),
                    rx.choice(int_i, min(a.n_explain, len(int_i)), replace=False)]
        bg = Xs[rx.choice(idx, min(a.n_background, len(idx)), replace=False)]
        expl = shap.KernelExplainer(f, bg)
        try:
            sv = expl.shap_values(Xs[sel], nsamples=a.nsamples, silent=True)
        except TypeError:
            sv = expl.shap_values(Xs[sel], nsamples=a.nsamples)
        sv = sv[0] if isinstance(sv, list) else np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[..., 0]
        base = float(np.ravel(expl.expected_value)[0])
        add_err = float(np.abs(sv.sum(1) + base - f(Xs[sel])).mean())
        tag = "_shuffle" if a.shuffle else ""
        np.savez_compressed(f"{out_dir}/{P}_n{N}_s{seed}{tag}.npz", sv=sv.astype(np.float32), xs=Xs[sel], y=y[sel],
                            ev=ev_of[sel], base=base, add_err=add_err, auroc_k5=float(np.mean(aucs)),
                            repro_diff=repro, fams=np.array(fams), ft_epoch=ep)
        msg = "no saved scores to compare" if np.isnan(repro) else (f"reproduces saved scores (max diff {repro:.1e})" if repro < 1e-3
              else f"DOES NOT MATCH saved scores (max diff {repro:.3f}): this is not the evaluated model, see notes")
        print(f"{P} seed {seed} N={N}{' SHUFFLED' if a.shuffle else ''} | test AUROC k=5: {np.mean(aucs):.3f} | {msg} | "
              f"additivity error {add_err:.1e} | explained {len(sel)} windows")
