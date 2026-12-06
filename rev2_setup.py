import numpy as np, simulate as S
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
_cache={}
def build_setup(seed):
    """Independent population draw + independent splits + independent Dirichlet(0.5) partition per seed."""
    if seed in _cache: return _cache[seed]
    S.RNG=np.random.default_rng(10_000+seed); X,y,_,_=S.generate_population(2600); idx=np.arange(len(y))
    ip,it=train_test_split(idx,test_size=0.2,stratify=y,random_state=seed); ip,iv=train_test_split(ip,test_size=0.125,stratify=y[ip],random_state=seed+1)
    ia,ic=train_test_split(ip,train_size=400,stratify=y[ip],random_state=seed+2)
    sc=StandardScaler().fit(X[ic]); Xs=sc.transform(X); parts=S.dirichlet_partition(len(ic),10,y[ic],alpha=0.5)
    out=dict(Xc=[Xs[ic][p] for p in parts],yc=[y[ic][p] for p in parts],Xv=Xs[iv],yv=y[iv],Xt=Xs[it],yt=y[it],anchor=(Xs[ia],y[ia]))
    _cache[seed]=out; return out
