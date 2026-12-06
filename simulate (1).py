"""
TA-FFL Simulation Harness
==========================
Generates a SYNTHETIC multimodal behavioral dataset calibrated to literature-reported
directional effects (nighttime unlocks, screen time, social session counts, sleep
duration, step count -> addiction severity / relapse risk), then runs a REAL federated
learning simulation (manual FedAvg-style weight averaging across sklearn MLP clients)
with a trust-aware aggregation layer, Byzantine-attack injection, and a relapse
prediction module. All numbers reported downstream come from this script's actual
execution -- none are copied from the uploaded reference manuscript.
"""
import numpy as np
import json, os, copy
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                              roc_auc_score, confusion_matrix, roc_curve)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

RNG = np.random.default_rng(42)
OUT = "/home/claude/artifacts"
os.makedirs(OUT, exist_ok=True)

FEATURES = ["nighttime_unlocks", "daily_screen_time_min", "social_sessions",
            "sleep_duration_min", "step_count", "app_switch_rate",
            "notification_resp_s", "session_duration_var"]
N_FEAT = len(FEATURES)

# ---------------------------------------------------------------------------
# 1. Synthetic multimodal behavioral data generator
# ---------------------------------------------------------------------------
def generate_population(n):
    """Generate n subjects with a latent addiction-risk factor driving 8 behavioral
    features in literature-consistent directions, then derive a 3-class severity
    label and a 14-day-horizon relapse label with temporal autocorrelation."""
    latent = RNG.normal(0, 1, n)  # latent risk factor
    noise = lambda scale: RNG.normal(0, scale, n)

    nighttime_unlocks = np.clip(3 + 4.5 * latent + noise(2.2), 0, None)
    screen_time = np.clip(180 + 95 * latent + noise(45), 20, 900)
    social_sessions = np.clip(4 + 6.0 * latent + noise(3.0), 0, None)
    sleep_duration = np.clip(430 - 55 * latent + noise(35), 120, 600)
    steps = np.clip(7200 - 1400 * latent + noise(1600), 200, 20000)
    app_switch = np.clip(18 + 9 * latent + noise(5), 0, None)
    notif_resp = np.clip(45 - 14 * latent + noise(12), 1, None)
    session_var = np.clip(0.3 + 0.22 * latent + noise(0.12), 0.01, None)

    X = np.stack([nighttime_unlocks, screen_time, social_sessions, sleep_duration,
                  steps, app_switch, notif_resp, session_var], axis=1)

    risk_score = (0.31 * (nighttime_unlocks - nighttime_unlocks.mean()) / nighttime_unlocks.std()
                  + 0.24 * (screen_time - screen_time.mean()) / screen_time.std()
                  + 0.19 * (social_sessions - social_sessions.mean()) / social_sessions.std()
                  - 0.17 * (sleep_duration - sleep_duration.mean()) / sleep_duration.std()
                  - 0.12 * (steps - steps.mean()) / steps.std()
                  + 0.10 * (app_switch - app_switch.mean()) / app_switch.std()
                  + noise(0.35))

    q1, q2 = np.quantile(risk_score, [0.55, 0.83])
    y = np.where(risk_score < q1, 0, np.where(risk_score < q2, 1, 2)).astype(int)

    # relapse label: higher among severity==2, with additional stochastic recurrence
    relapse_prob = 0.06 + 0.30 * (y == 2) + 0.10 * (y == 1) + 0.08 * (risk_score > q2)
    relapse_prob = np.clip(relapse_prob + noise(0.05), 0.01, 0.95)
    relapse = (RNG.random(n) < relapse_prob).astype(int)

    return X, y, relapse, risk_score

def dirichlet_partition(n, n_clients, y, alpha=0.5):
    """Partition indices across clients using a Dirichlet distribution over classes,
    inducing label heterogeneity as described in the methodology (alpha=0.5)."""
    idx_by_class = [np.where(y == c)[0] for c in np.unique(y)]
    client_idx = [[] for _ in range(n_clients)]
    for c_idx in idx_by_class:
        RNG.shuffle(c_idx)
        proportions = RNG.dirichlet(alpha * np.ones(n_clients))
        splits = (np.cumsum(proportions) * len(c_idx)).astype(int)[:-1]
        parts = np.split(c_idx, splits)
        for i, p in enumerate(parts):
            client_idx[i].extend(p.tolist())
    return [np.array(sorted(idx)) for idx in client_idx]

# ---------------------------------------------------------------------------
# 2. Manual FedAvg-style weight averaging over sklearn MLPClassifier clients
# ---------------------------------------------------------------------------
def init_global_model(Xs, ys, lr_init=0.01):
    m = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1, warm_start=True,
                       learning_rate_init=lr_init, random_state=0)
    # ensure the dummy init batch contains all 3 classes so classes_ is fixed correctly
    idx0 = np.where(ys == 0)[0][:4]; idx1 = np.where(ys == 1)[0][:4]; idx2 = np.where(ys == 2)[0][:4]
    seed_idx = np.concatenate([idx0, idx1, idx2])
    m.fit(Xs[seed_idx], ys[seed_idx])
    return m

def get_weights(model):
    return [c.copy() for c in model.coefs_], [b.copy() for b in model.intercepts_]

def set_weights(model, coefs, intercepts):
    model.coefs_ = [c.copy() for c in coefs]
    model.intercepts_ = [b.copy() for b in intercepts]

def flatten(coefs, intercepts):
    return np.concatenate([c.ravel() for c in coefs] + [b.ravel() for b in intercepts])

ANCHOR_X, ANCHOR_Y = None, None  # set externally before running federated rounds

def local_update(global_model, X, y, epochs=3):
    local = copy.deepcopy(global_model)
    local.warm_start = True
    if ANCHOR_X is not None:
        Xa = np.vstack([X, ANCHOR_X])
        ya = np.concatenate([y, ANCHOR_Y])
    else:
        Xa, ya = X, y
    for _ in range(epochs):
        local.partial_fit(Xa, ya)
    return get_weights(local)

def byzantine_corrupt(coefs, intercepts, kind="sign_flip", scale=6.0):
    c2 = [-scale * c for c in coefs] if kind == "sign_flip" else [c + RNG.normal(0, scale, c.shape) for c in coefs]
    b2 = [-scale * b for b in intercepts] if kind == "sign_flip" else [b + RNG.normal(0, scale, b.shape) for b in intercepts]
    return c2, b2

def cosine_sim(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def softmax(x):
    x = np.array(x)
    e = np.exp(x - x.max())
    return e / e.sum()

# ---------------------------------------------------------------------------
# 3. Federated training loop with configurable aggregation strategy
# ---------------------------------------------------------------------------
def run_federated(client_X, client_y, X_val, y_val, X_test, y_test,
                   strategy="fedavg", rounds=60, byz_fraction=0.0,
                   dp_sigma=0.0, alpha=0.4, beta=0.35, gamma=0.25,
                   participation=0.8, seed=0, local_epochs=2, lr_init=0.01,
                   client_epochs=None):
    """
    strategy: "fedavg" | "fedprox_like" | "trust" (TAFA) | "fednova" | "scaffold"

    client_epochs: optional dict {client_id: n_local_epochs}. If None, every client
        uses `local_epochs` uniformly (backward-compatible with all existing experiments).
        Passing a heterogeneous dict is what makes FedNova's per-client step-count
        normalization empirically distinct from FedAvg; under uniform epochs, FedNova's
        normalization reduces to FedAvg's size-weighted average by construction (Wang
        et al., NeurIPS 2020) — this is a correct, disclosed property of the method,
        not a simulation bug, and is reported as such wherever FedNova is evaluated
        under the uniform-epoch protocol.

    "scaffold" is SCAFFOLD-approx: sklearn's MLPClassifier does not expose raw
        per-step gradients, so the control-variate correction (Karimireddy et al.,
        ICML 2020) is applied at the accumulated-parameter-delta level rather than
        inside the local SGD loop, using eta_eff = local_epochs * lr_init as the
        step-size*steps scaling factor. This approximation is disclosed explicitly
        in the manuscript wherever SCAFFOLD results are reported.
    """
    rng_local = np.random.default_rng(seed)
    n_clients = len(client_X)
    n_byz = int(round(byz_fraction * n_clients))
    byz_ids = set(rng_local.choice(n_clients, size=n_byz, replace=False)) if n_byz > 0 else set()

    global_model = init_global_model(np.vstack(client_X), np.concatenate(client_y), lr_init=lr_init)
    g_coefs, g_ints = get_weights(global_model)
    reliability = {i: 0.5 for i in range(n_clients)}  # historical EMA reliability (TAFA)
    acc_curve, round_ids = [], []

    if client_epochs is None:
        client_epochs = {i: local_epochs for i in range(n_clients)}

    # SCAFFOLD persistent state: server control variate c, per-client control variates c_i
    if strategy == "scaffold":
        c_coefs = [np.zeros_like(c) for c in g_coefs]
        c_ints = [np.zeros_like(b) for b in g_ints]
        ci_coefs = {i: [np.zeros_like(c) for c in g_coefs] for i in range(n_clients)}
        ci_ints = {i: [np.zeros_like(b) for b in g_ints] for i in range(n_clients)}

    for r in range(rounds):
        participants = sorted(rng_local.choice(n_clients,
                               size=max(2, int(participation * n_clients)), replace=False))
        deltas, sizes, cids, taus = [], [], [], []
        for i in participants:
            tau_i = client_epochs.get(i, local_epochs)
            coefs, ints = local_update(global_model, client_X[i], client_y[i], epochs=tau_i)
            if i in byz_ids and r % 2 == 0:
                coefs, ints = byzantine_corrupt(coefs, ints, kind="sign_flip", scale=5.0)
            d_coefs = [c - gc for c, gc in zip(coefs, g_coefs)]
            d_ints = [b - gb for b, gb in zip(ints, g_ints)]
            deltas.append((d_coefs, d_ints))
            sizes.append(len(client_y[i]))
            cids.append(i)
            taus.append(tau_i)

        flat_deltas = [flatten(dc, di) for dc, di in deltas]

        if strategy == "fedavg":
            weights = np.array(sizes, dtype=float)
            weights = weights / weights.sum()
            use_deltas = deltas
        elif strategy == "fedprox_like":
            norms = np.array([np.linalg.norm(fd) for fd in flat_deltas])
            inv = 1.0 / (1.0 + np.abs(norms - np.median(norms)))
            weights = inv / inv.sum()
            use_deltas = deltas
        elif strategy == "fednova":
            # Normalize each client's accumulated delta by its own local step count tau_i,
            # then rescale the aggregate by the effective step count tau_eff (Wang et al. 2020).
            p = np.array(sizes, dtype=float); p = p / p.sum()
            tau_arr = np.array(taus, dtype=float)
            tau_eff = float(np.sum(p * tau_arr))
            norm_deltas = []
            for (dc, di), tau_i in zip(deltas, tau_arr):
                norm_deltas.append(([c / tau_i for c in dc], [b / tau_i for b in di]))
            use_deltas = norm_deltas
            weights = p * tau_eff  # rescaled so the weighted sum below reproduces tau_eff * sum(p_i * d_i)
        elif strategy == "scaffold":
            corrected_deltas = []
            ci_updates = {}
            for j, i in enumerate(cids):
                dc, di = deltas[j]
                eta_eff = max(1e-8, taus[j] * lr_init)
                # Emulate the SCAFFOLD-corrected local trajectory by adding the
                # control-variate drift term to the plain (uncorrected) observed delta:
                # corrected_delta = uncorrected_delta + eta_eff * (c_i - c)
                dc_corr = [d + eta_eff * (cl - cg) for d, cl, cg in zip(dc, ci_coefs[i], c_coefs)]
                di_corr = [d + eta_eff * (cl - cg) for d, cl, cg in zip(di, ci_ints[i], c_ints)]
                corrected_deltas.append((dc_corr, di_corr))
                # client control-variate update (SCAFFOLD Option II):
                # c_i <- c_i - c - corrected_delta / eta_eff
                new_ci_coefs = [cl - cg - d / eta_eff for cl, cg, d in zip(ci_coefs[i], c_coefs, dc_corr)]
                new_ci_ints = [cl - cg - d / eta_eff for cl, cg, d in zip(ci_ints[i], c_ints, di_corr)]
                ci_updates[i] = (new_ci_coefs, new_ci_ints)
            use_deltas = corrected_deltas
            weights = np.array(sizes, dtype=float); weights = weights / weights.sum()
            # server control variate: c += (1/n_clients) * sum_participating (c_i_new - c_i_old)
            for i in cids:
                new_ci_coefs, new_ci_ints = ci_updates[i]
                for k in range(len(c_coefs)):
                    c_coefs[k] += (new_ci_coefs[k] - ci_coefs[i][k]) / n_clients
                for k in range(len(c_ints)):
                    c_ints[k] += (new_ci_ints[k] - ci_ints[i][k]) / n_clients
                ci_coefs[i], ci_ints[i] = new_ci_coefs, new_ci_ints
        else:  # trust-aware (TAFA) — FLTrust-style root/anchor reference direction
            server_coefs, server_ints = local_update(global_model, ANCHOR_X, ANCHOR_Y, epochs=3)
            server_dc = [c - gc for c, gc in zip(server_coefs, g_coefs)]
            server_di = [b - gb for b, gb in zip(server_ints, g_ints)]
            server_flat = flatten(server_dc, server_di)
            server_norm = np.linalg.norm(server_flat) + 1e-8

            trust_scores, clipped_deltas = [], []
            for j, i in enumerate(cids):
                fd = flat_deltas[j]
                cs = max(0.0, cosine_sim(fd, server_flat))  # ReLU-clipped cosine (FLTrust)
                mmd_proxy = np.linalg.norm(fd - server_flat) / server_norm
                mmd_term = 1.0 / (1.0 + mmd_proxy)
                hist = reliability[i]
                tau = alpha * cs + beta * mmd_term + gamma * hist
                trust_scores.append(tau)
                # norm-clip client update to the server reference magnitude (bounds damage
                # even if a corrupted update spuriously achieves cs > 0)
                fd_norm = np.linalg.norm(fd) + 1e-8
                scale = min(1.0, server_norm / fd_norm)
                dc_clip = [c * scale for c in deltas[j][0]]
                di_clip = [b * scale for b in deltas[j][1]]
                clipped_deltas.append((dc_clip, di_clip))
                reliability[i] = 0.8 * reliability[i] + 0.2 * cs

            ts = np.array(trust_scores)
            weights = ts / ts.sum() if ts.sum() > 1e-8 else np.ones(len(ts)) / len(ts)
            use_deltas = clipped_deltas

        agg_coefs = [np.zeros_like(c) for c in g_coefs]
        agg_ints = [np.zeros_like(b) for b in g_ints]
        for w, (dc, di) in zip(weights, use_deltas):
            for k in range(len(agg_coefs)):
                agg_coefs[k] += w * dc[k]
            for k in range(len(agg_ints)):
                agg_ints[k] += w * di[k]

        if dp_sigma > 0:
            agg_coefs = [c + rng_local.normal(0, dp_sigma, c.shape) for c in agg_coefs]
            agg_ints = [b + rng_local.normal(0, dp_sigma, b.shape) for b in agg_ints]

        g_coefs = [gc + ac for gc, ac in zip(g_coefs, agg_coefs)]
        g_ints = [gb + ab for gb, ab in zip(g_ints, agg_ints)]
        set_weights(global_model, g_coefs, g_ints)

        preds = global_model.predict(X_val)
        acc = accuracy_score(y_val, preds)
        acc_curve.append(acc)
        round_ids.append(r + 1)

    final_preds = global_model.predict(X_test)
    final_proba = global_model.predict_proba(X_test)
    return {
        "model": global_model, "acc_curve": acc_curve, "rounds": round_ids,
        "test_preds": final_preds, "test_proba": final_proba,
        "byz_ids": list(byz_ids)
    }

print("Simulation module loaded.")
