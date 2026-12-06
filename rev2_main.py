import sys, time, numpy as np, pandas as pd
sys.path.insert(0,"/home/claude")
from rev_core import run
from rev2_setup import build_setup
A="/home/claude/artifacts/"; t0=time.time(); SEEDS=list(range(11000,11010))
import os
def load(name):
    return pd.read_csv(A+name).to_dict("records") if os.path.exists(A+name) else []
def go(name, rows):
    pd.DataFrame(rows).to_csv(A+name,index=False)
# ---- E2: stronger attacks, independent partitions, more malicious clients ----
M={"FedAvg":dict(strategy="fedavg"),"Coord. median":dict(strategy="median"),"Trimmed mean":dict(strategy="trimmed"),"Multi-Krum":dict(strategy="multikrum"),
   "FLTrust-style":dict(strategy="fltrust"),"Clipping only":dict(strategy="tafa",abg=(0,0,0)),"TAFA":dict(strategy="tafa")}
rows=load("rev2_stronger_attacks.csv"); done={(r["attack"],r["frac"],r["method"],r["seed"]) for r in rows}
for att in ["alie","directed","adaptive90","backdoor_strong"]:
    for fr in [0.3]:
        for m,kw in M.items():
            for s in SEEDS:
                if (att,fr,m,s) in done: continue
                o=run(attack=att,byz_fraction=fr,seed=s,**build_setup(s),**kw)
                rows.append(dict(attack=att,frac=fr,method=m,seed=s,accuracy=o["accuracy"],f1=o["f1"],asr=o["asr"]))
            go("rev2_stronger_attacks.csv",rows)
        go("rev2_stronger_attacks.csv",rows); print("E2",att,fr,round(time.time()-t0),flush=True)
# ---- E3: calibration set, decoupled scoring vs training use ----
base={s:build_setup(s)["anchor"] for s in SEEDS[:8]}
def variant(name,AX,AY,rng):
    if name=="clean": return AX,AY
    if name=="30% label corruption":
        y=AY.copy(); k=rng.choice(len(y),int(.3*len(y)),replace=False); y[k]=(y[k]+rng.integers(1,3,len(k)))%3; return AX,y
    if name=="feature shift +0.5 SD": return AX+0.5,AY
    if name=="size 50":
        idx=np.concatenate([rng.choice(np.where(AY==c)[0],max(2,int(50*(AY==c).mean())),replace=False) for c in range(3)]); return AX[idx],AY[idx]
MODES={"scoring only (TAFA, anchor not used for client training)":dict(strategy="tafa",anchor_train=False),
       "training only (FedAvg, anchor added to client data)":dict(strategy="fedavg",anchor_train=True),
       "scoring + training (TAFA, current design)":dict(strategy="tafa",anchor_train=True),
       "neither (FedAvg, no anchor use)":dict(strategy="fedavg",anchor_train=False)}
rows=load("rev2_calibration_decoupled.csv"); done={(r["attack"],r["calibration"],r["mode"],r["seed"]) for r in rows}
for att,fr in [("none",0.0),("sign_flip",0.2)]:
    for vn in ["clean","30% label corruption","feature shift +0.5 SD"]:
        for mn,kw in MODES.items():
            for s in SEEDS[:6]:
                if (att,vn,mn,s) in done: continue
                st=build_setup(s); AX,AY=variant(vn,*st["anchor"],np.random.default_rng(s))
                o=run(attack=att,byz_fraction=fr,seed=s,**{**st,"anchor":(AX,AY)},**kw)
                rows.append(dict(attack=att,calibration=vn,mode=mn,seed=s,accuracy=o["accuracy"]))
        go("rev2_calibration_decoupled.csv",rows); print("E3",att,vn,round(time.time()-t0),flush=True)
# ---- E4: component ablation under conditions where distance/history/clipping could matter ----
V={"Full TAFA":dict(strategy="tafa"),"No clipping":dict(strategy="tafa",clip=False),"Clipping only":dict(strategy="tafa",abg=(0,0,0)),
   "Cosine + clip":dict(strategy="tafa",abg=(1,0,0)),"Distance + clip":dict(strategy="tafa",abg=(0,1,0)),"History + clip":dict(strategy="tafa",abg=(0,0,1)),"FLTrust-style":dict(strategy="fltrust")}
rows=load("rev2_ablation_hard.csv"); done={(r["attack"],r["frac"],r["variant"],r["seed"]) for r in rows}
for att,fr in [("sign_flip_int",0.2),("adaptive90",0.3),("alie",0.3)]:
    for vn,kw in V.items():
        for s in SEEDS[:8]:
            if (att,fr,vn,s) in done: continue
            o=run(attack=att,byz_fraction=fr,seed=s,**build_setup(s),**kw)
            rows.append(dict(attack=att,frac=fr,variant=vn,seed=s,accuracy=o["accuracy"]))
    go("rev2_ablation_hard.csv",rows); print("E4",att,round(time.time()-t0),flush=True)
print("DONE",flush=True)
