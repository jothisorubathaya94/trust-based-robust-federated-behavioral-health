"""RECONSTRUCTED data-setup module (original run_experiments.py was not supplied).
Population 2600 synthetic users, 10 clients, Dirichlet(0.5), 400-sample trusted anchor set,
fixed val/test split, standardisation. Replace with the authors' original file to reproduce
manuscript headline numbers exactly."""
import numpy as np
import simulate as S
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split

X, y, relapse, risk = S.generate_population(2600)
idx = np.arange(len(y))
idx_trainpool, idx_test = train_test_split(idx, test_size=0.2, stratify=y, random_state=1)
idx_trainpool, idx_val = train_test_split(idx_trainpool, test_size=0.125, stratify=y[idx_trainpool], random_state=2)
idx_anchor, idx_clients = train_test_split(idx_trainpool, train_size=400, stratify=y[idx_trainpool], random_state=3)
sc = StandardScaler().fit(X[idx_clients])
Xs = sc.transform(X)
X_pool, y_pool = Xs[idx_clients], y[idx_clients]
X_val, y_val = Xs[idx_val], y[idx_val]
X_test, y_test = Xs[idx_test], y[idx_test]
S.ANCHOR_X, S.ANCHOR_Y = Xs[idx_anchor], y[idx_anchor]
parts = S.dirichlet_partition(len(y_pool), 10, y_pool, alpha=0.5)
client_X = [X_pool[p] for p in parts]; client_y = [y_pool[p] for p in parts]

def eval_metrics(yt, yp, proba):
    p, r, f, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    try: a = roc_auc_score(yt, proba, multi_class="ovr")
    except Exception: a = float("nan")
    return dict(accuracy=accuracy_score(yt, yp), precision=p, recall=r, f1=f, auc=a)
def proba_full3(m, X): return m.predict_proba(X)
