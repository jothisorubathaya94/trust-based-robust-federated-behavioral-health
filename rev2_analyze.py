import pandas as pd, numpy as np
from scipy import stats
A="/home/claude/artifacts/"
def tost(diff,margin=0.02,alpha=0.05):
    n=len(diff); m=diff.mean(); se=diff.std(ddof=1)/np.sqrt(n); t=stats.t.ppf(1-alpha,n-1); lo,hi=m-t*se,m+t*se
    return m,lo,hi,("equivalent (±%.2f)"%margin if (lo>-margin and hi<margin) else "inconclusive" if (hi>-margin and lo<margin) else "different")
def pair_table(df,key,grp,base,extra=[]):
    rows=[]
    for g,d in df.groupby(grp):
        piv=d.pivot(index="seed",columns=key,values="accuracy")
        for m in piv.columns:
            if m==base: continue
            mm,lo,hi,v=tost((piv[base]-piv[m]).values); rows.append(dict(cond=g,vs=m,mean_diff=mm,ci90_lo=lo,ci90_hi=hi,verdict=v))
    return pd.DataFrame(rows)
if __name__=="__main__":
    e2=pd.read_csv(A+"rev2_stronger_attacks.csv"); e2["cond"]=e2.attack+"@"+(e2.frac*100).astype(int).astype(str)+"%"
    s=e2.groupby(["cond","method"]).accuracy.agg(["mean","std"]).round(3).unstack("method"); print(s.to_string())
    print(e2[e2.attack=="backdoor_strong"].groupby(["cond","method"]).asr.mean().round(3).unstack("method").to_string())
    pt=pair_table(e2,"method","cond","TAFA"); pt.to_csv(A+"rev2_equivalence_e2.csv",index=False); print(pt.round(3).to_string())
    try:
        e3=pd.read_csv(A+"rev2_calibration_decoupled.csv"); print(e3.groupby(["attack","calibration","mode"]).accuracy.agg(["mean","std"]).round(3).to_string())
    except Exception as e: print("e3 pending",e)
    try:
        e4=pd.read_csv(A+"rev2_ablation_hard.csv"); e4["cond"]=e4.attack+"@"+(e4.frac*100).astype(int).astype(str)+"%"
        print(e4.groupby(["cond","variant"]).accuracy.agg(["mean","std"]).round(3).unstack("variant").to_string())
        pt4=pair_table(e4,"variant","cond","Full TAFA"); pt4.to_csv(A+"rev2_equivalence_e4.csv",index=False); print(pt4.round(3).to_string())
    except Exception as e: print("e4 pending",e)
