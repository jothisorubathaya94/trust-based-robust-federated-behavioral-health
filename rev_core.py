"""Revision-round federated runner: same MLP(32,16) pipeline, data partition, trusted anchor set, client
sampling and Gaussian-noise step as simulate.py, with extra aggregators and attacks added."""
import numpy as np, copy, time
import simulate as S
from sklearn.metrics import accuracy_score
from run_experiments import client_X, client_y, X_val, y_val, X_test, y_test, eval_metrics

def shapes_of(model):
    return [c.shape for c in model.coefs_], [b.shape for b in model.intercepts_]

def unflat(v, cs, bs):
    out_c, out_b, p = [], [], 0
    for s in cs:
        n = int(np.prod(s)); out_c.append(v[p:p+n].reshape(s)); p += n
    for s in bs:
        n = int(np.prod(s)); out_b.append(v[p:p+n].reshape(s)); p += n
    return out_c, out_b

def local_train_free(global_model, X, y, epochs):
    """Local training WITHOUT the shared anchor set (used by attackers)."""
    m = copy.deepcopy(global_model); m.warm_start = True
    stub_idx = [int(np.where(S.ANCHOR_Y == c)[0][0]) for c in (0, 1, 2)]   # class-coverage stubs, ~zero weight
    Xa = np.vstack([X, S.ANCHOR_X[stub_idx]]); ya = np.concatenate([y, S.ANCHOR_Y[stub_idx]])
    sw = np.concatenate([np.ones(len(y)), np.full(3, 1e-9)])
    for _ in range(epochs): m.partial_fit(Xa, ya, sample_weight=sw)
    return S.get_weights(m)

TRIG_IDX, TRIG_VAL, TARGET = 7, 3.0, 0
def poison_data(X, y, rng, frac=0.3):
    X2, y2 = X.copy(), y.copy()
    k = max(1, int(frac * len(y2)))
    idx = rng.choice(len(y2), size=k, replace=False)
    X2[idx, TRIG_IDX] = TRIG_VAL; y2[idx] = TARGET
    return X2, y2

def aggregate(strategy, D, sizes, ref, ref_norm, rel, cids, abg, clip, f_assumed=2):
    n, P = D.shape
    if strategy == "fedavg":
        w = np.array(sizes, float); w /= w.sum(); return w @ D, None
    if strategy == "median": return np.median(D, axis=0), None
    if strategy == "trimmed":
        k = 2; Ds = np.sort(D, axis=0); return Ds[k:n-k].mean(axis=0), None
    if strategy in ("krum", "multikrum"):
        d2 = ((D[:, None, :] - D[None, :, :])**2).sum(-1)
        m = max(1, n - f_assumed - 2)
        sc = np.array([np.sort(d2[i][np.arange(n) != i])[:m].sum() for i in range(n)])
        if strategy == "krum": return D[int(np.argmin(sc))], None
        sel = np.argsort(sc)[:max(1, n - f_assumed)]; return D[sel].mean(axis=0), None
    if strategy == "rfa":
        z = D.mean(axis=0)
        for _ in range(10):
            dist = np.linalg.norm(D - z, axis=1) + 1e-8; w = 1/dist; z = (w[:, None]*D).sum(0)/w.sum()
        return z, None
    if strategy == "fltrust":
        cs = np.array([max(0.0, S.cosine_sim(d, ref)) for d in D])
        Dn = np.array([d * ref_norm / (np.linalg.norm(d) + 1e-8) for d in D])
        w = cs / cs.sum() if cs.sum() > 1e-8 else np.zeros(n)
        return w @ Dn, None
    # trust-aware family (TAFA and its ablations)
    a, b, g = abg
    taus, Dc = [], []
    for j, i in enumerate(cids):
        d = D[j]; cs = max(0.0, S.cosine_sim(d, ref))
        mm = 1.0 / (1.0 + np.linalg.norm(d - ref) / ref_norm)
        taus.append(a*cs + b*mm + g*rel[i])
        Dc.append(d * min(1.0, ref_norm / (np.linalg.norm(d) + 1e-8)) if clip else d)
        rel[i] = 0.8*rel[i] + 0.2*cs
    t = np.array(taus); w = t / t.sum() if t.sum() > 1e-8 else np.ones(n)/n
    return w @ np.array(Dc), t

def run(strategy="fedavg", attack="none", byz_fraction=0.2, seed=0, rounds=60, dp_sigma=0.0,
        participation=0.8, local_epochs=2, lr_init=0.01, abg=(0.4, 0.35, 0.25), clip=True,
        Xc=None, yc=None, Xv=None, yv=None, Xt=None, yt=None, anchor=None, adaptive_cos=0.7,
        dp_fixed=None, anchor_train=True, attack_cos=None):
    """dp_fixed: dict(C=..., z=...) -> DP-TAFA variant with fixed clip bound C, un-normalised trust gate and
    Gaussian noise std z*C/N_participants (client-level add/remove sensitivity C/N)."""
    Xc = client_X if Xc is None else Xc; yc = client_y if yc is None else yc
    Xv = X_val if Xv is None else Xv; yv = y_val if yv is None else yv
    Xt = X_test if Xt is None else Xt; yt = y_test if yt is None else yt
    if anchor is not None: S.ANCHOR_X, S.ANCHOR_Y = anchor
    rng = np.random.default_rng(seed); n = len(Xc)
    n_byz = int(round(byz_fraction * n)) if attack != "none" else 0
    byz = set(rng.choice(n, size=n_byz, replace=False)) if n_byz else set()
    gm = S.init_global_model(np.vstack(Xc), np.concatenate(yc), lr_init=lr_init)
    gc, gi = S.get_weights(gm); cs_, bs_ = shapes_of(gm)
    g = S.flatten(gc, gi); rel = {i: 0.5 for i in range(n)}
    curve, ref_norms, t_start = [], [], time.time()
    need_ref = strategy in ("fltrust", "tafa") or attack in ("adaptive", "adaptive90") or dp_fixed is not None
    for r in range(rounds):
        parts = sorted(rng.choice(n, size=max(2, int(participation*n)), replace=False))
        D, sizes, cids, honest_mal = [], [], [], []
        for i in parts:
            if anchor_train: c, b = S.local_update(gm, Xc[i], yc[i], epochs=local_epochs)
            else: c, b = local_train_free(gm, Xc[i], yc[i], local_epochs)
            d = S.flatten(c, b) - g
            if i in byz and attack == "sign_flip_int" and r % 2 == 0: d = -5.0 * d
            if i in byz and attack in ("alie", "directed"): honest_mal.append(len(D))
            if i in byz and attack == "backdoor_strong":
                Xp, yp = poison_data(Xc[i], yc[i], rng, frac=0.5)
                c2, b2 = local_train_free(gm, Xp, yp, local_epochs); d = 10.0 * (S.flatten(c2, b2) - g)
            if i in byz:
                if attack == "sign_flip": d = -5.0 * d
                elif attack == "lowmag": d = -0.5 * d
                elif attack == "label_flip":
                    c2, b2 = local_train_free(gm, Xc[i], (yc[i] + 1) % 3, local_epochs); d = S.flatten(c2, b2) - g
                elif attack in ("backdoor", "model_replace"):
                    Xp, yp = poison_data(Xc[i], yc[i], rng)
                    c2, b2 = local_train_free(gm, Xp, yp, local_epochs); d = S.flatten(c2, b2) - g
                    if attack == "model_replace": d = 5.0 * d
                elif attack in ("adaptive", "adaptive90"): honest_mal.append(len(D))
            D.append(d); sizes.append(len(yc[i])); cids.append(i)
        D = np.array(D)
        ref = None; ref_norm = 1.0
        if need_ref:
            sc, sb = S.local_update(gm, S.ANCHOR_X, S.ANCHOR_Y, epochs=3)
            ref = S.flatten(sc, sb) - g; ref_norm = np.linalg.norm(ref) + 1e-8; ref_norms.append(ref_norm)
        if attack in ("adaptive", "adaptive90") and honest_mal:   # colluding, cosine-preserving, norm-matched poison
            u = ref / ref_norm; dm = D[honest_mal].mean(axis=0); pv = -dm; pv = pv - (pv @ u) * u
            pv = pv / (np.linalg.norm(pv) + 1e-8)
            ac = 0.9 if attack == 'adaptive90' else adaptive_cos
            crafted = ref_norm * (ac * u + np.sqrt(1 - ac**2) * pv)
            for j in honest_mal: D[j] = crafted
        if attack in ("alie", "directed") and honest_mal:      # omniscient attackers: use statistics of the honest updates
            hon = [j for j in range(len(D)) if j not in honest_mal]; mu = D[hon].mean(0); sd = D[hon].std(0)
            for j in honest_mal: D[j] = (mu - 1.0 * sd) if attack == "alie" else (-1.0 * mu)
        if dp_fixed is not None:
            C = dp_fixed["C"]; N = len(parts); gate = []; Dc = []
            for j, i in enumerate(cids):
                cs = max(0.0, S.cosine_sim(D[j], ref)); mm = 1/(1+np.linalg.norm(D[j]-ref)/ref_norm)
                gate.append(abg[0]*cs + abg[1]*mm + abg[2]*rel[i]); rel[i] = 0.8*rel[i] + 0.2*cs
                Dc.append(D[j] * min(1.0, C/(np.linalg.norm(D[j]) + 1e-8)))
            agg = (np.array(gate)[:, None] * np.array(Dc)).sum(0) / N
            agg = agg + rng.normal(0, dp_fixed["z"] * C / N, agg.shape)
        else:
            agg, _ = aggregate(strategy, D, sizes, ref, ref_norm, rel, cids, abg, clip)
            if dp_sigma > 0: agg = agg + rng.normal(0, dp_sigma, agg.shape)
        g = g + agg; c2, b2 = unflat(g, cs_, bs_); S.set_weights(gm, c2, b2)
        curve.append(accuracy_score(yv, gm.predict(Xv)))
    out = eval_metrics(yt, gm.predict(Xt), gm.predict_proba(Xt))
    mask = yt != TARGET; Xtr = Xt[mask].copy(); Xtr[:, TRIG_IDX] = TRIG_VAL
    out["asr"] = float((gm.predict(Xtr) == TARGET).mean())
    out["clean_target_rate"] = float((gm.predict(Xt[mask]) == TARGET).mean())
    out.update(curve=curve, ref_norms=ref_norms, model=gm, secs=time.time()-t_start, P=len(g))
    return out
