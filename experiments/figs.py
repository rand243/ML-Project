import pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from explib import R, ci, paired
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":200,"font.family":"DejaVu Sans"})
NAVY,TEAL,RED,GREY,ORG="#1f3a5f","#1b998b","#d1495b","#8d99ae","#edae49"
def err(k): m,lo,hi=ci(R[k]["folds"]["f1"]); return m,m-lo,hi-m

# ---- Fig 1: macro-F1 vs number of columns (primary research question)
fig,ax=plt.subplots(figsize=(6.4,3.3))
lr_x=[6,14,21,30,38,52]; lr_y=[.6629,.6904,.6990,.7126,.7126,.7083]
ax.plot(lr_x,lr_y,"s--",c=GREY,ms=4,label="Logistic regression + L1 (Week 2, 3x5-fold)")
keys=["SW|L1 C=0.005","SW|L1 C=0.01","SW|L1 C=0.02","S1|full|RF|L1","SW|L1 C=0.1","SW|L1 C=0.5","S1|full|RF|noselect"]
xs=[R[k]["ncols"] for k in keys]; ys=[];es=[]
for k in keys: m,a,b=err(k); ys.append(m); es.append([a,b])
ax.errorbar(xs,ys,yerr=np.array(es).T,fmt="o-",c=NAVY,capsize=2.5,ms=4.5,label="Random forest + L1 (95% CI)")
pk=["SW|PCA 80% variance","AB|+PCA 90% variance","SW|PCA 95% variance","SW|PCA 99% variance"]
px=[R[k]["ncols"] for k in pk]; pm=[];pe=[]
for k in pk: m,a,b=err(k); pm.append(m); pe.append([a,b])
ax.errorbar(px,pm,yerr=np.array(pe).T,fmt="^",c=RED,capsize=2.5,ms=5,label="Random forest + PCA (80/90/95/99% variance)")
full=ci(R["S1|full|RF|L1"]["folds"]["f1"])[0]
ax.axhline(full-0.02,c=TEAL,ls=":",lw=1); ax.text(3,full-0.0185,"full model - 0.02",c=TEAL,fontsize=7,ha="left",va="top")
ax.set_xlabel("Columns entering the classifier"); ax.set_ylabel("Macro-F1 (CV)")
ax.set_xlim(2,62); ax.set_ylim(0.625,0.75); ax.legend(fontsize=7,loc="lower right",frameon=False)
plt.tight_layout(); plt.savefig("fig/fig_rq_curve.png"); plt.close()

# ---- Fig 2: stages
fig,axs=plt.subplots(1,2,figsize=(6.4,2.8),gridspec_kw={"width_ratios":[1.1,1]})
st=["enrolment","semester1","full"]; lab=["Enrolment","+ Sem. 1","+ Sem. 2\n(full year)"]
ax=axs[0]; w=.36
for j,(mod,c,name) in enumerate([("LR|L1",GREY,"Logistic reg."),("RF|L1",NAVY,"Random forest")]):
    ms=[];es=[]
    for s in st: m,a,b=err(f"S1|{s}|{mod}"); ms.append(m); es.append([a,b])
    ax.bar(np.arange(3)+(j-.5)*w,ms,w,yerr=np.array(es).T,capsize=2,color=c,label=name)
    for i,m in enumerate(ms): ax.text(i+(j-.5)*w,m+0.03,f"{m:.2f}",ha="center",fontsize=7)
fm=ci(R["S1|full|RF|L1"]["folds"]["f1"])[0]
ax.axhline(fm-.02,c=TEAL,ls=":",lw=1); ax.text(-0.45,fm-.02+.006,"full - 0.02",c=TEAL,fontsize=7,ha="left")
ax.set_xticks(range(3)); ax.set_xticklabels(lab); ax.set_ylim(0.4,0.82); ax.set_ylabel("Macro-F1 (CV, 95% CI)"); ax.legend(fontsize=7,frameon=False,loc="upper left")
ax=axs[1]
for j,(cls,c) in enumerate([("rec_D",RED),("rec_E",ORG)]):
    v=[np.mean(R[f"S1|{s}|RF|L1"]["folds"][cls]) for s in st]
    ax.plot(range(3),v,"o-",c=c,label="Dropout recall" if cls=="rec_D" else "Enrolled recall")
    for i,x in enumerate(v): ax.text(i,x+0.015,f"{x:.2f}",ha="center",fontsize=7,color=c)
ax.set_xticks(range(3)); ax.set_xticklabels(lab); ax.set_ylim(0.2,0.85); ax.set_ylabel("Recall (CV, RF)"); ax.legend(fontsize=7,frameon=False,loc="lower right")
plt.tight_layout(); plt.savefig("fig/fig_stages.png"); plt.close()

# ---- Fig 3: ablation forest plot
ref="S1|full|RF|L1"
items=[("+ PCA (90% variance)","AB|+PCA 90% variance"),("No class weighting","AB|No class weighting"),
       ("No trajectory features","AB|No trajectory features"),("Default RF hyperparameters","AB|Default RF hyperparameters"),
       ("One-hot instead of target enc.","AB|One-hot instead of target encoding"),
       ("No feature engineering / selection\n(raw 36 features, 106 cols)","AB|No feature engineering, no selection (raw 36, one-hot)"),
       ("No feature selection (58 cols)","S1|full|RF|noselect"),("Logistic regression instead of RF","S1|full|LR|L1")]
fig,ax=plt.subplots(figsize=(6.4,3.2))
for i,(l,k) in enumerate(items[::-1]):
    d=paired(R[k]["folds"]["f1"],R[ref]["folds"]["f1"]); sig=d[3]<0.05
    ax.errorbar(d[0],i,xerr=[[d[0]-d[1]],[d[2]-d[0]]],fmt="o",c=RED if sig else NAVY,capsize=2.5,ms=5)
ax.set_yticks(range(len(items))); ax.set_yticklabels([l for l,_ in items[::-1]],fontsize=7.5)
ax.axvline(0,c="k",lw=.8); ax.set_xlabel("Change in macro-F1 vs full pipeline (paired, 95% CI; red = p < 0.05)")
plt.tight_layout(); plt.savefig("fig/fig_ablation.png"); plt.close()

# ---- Fig 4: error analysis
d=pd.read_pickle("err_df.pkl")
fig,axs=plt.subplots(1,3,figsize=(7.2,2.7))
ax=axs[0]
g=[("Age <=19",d["Age band"]=="<=19"),("Age 20-24",d["Age band"]=="20-24"),("Age 25-29",d["Age band"]=="25-29"),("Age 30+",d["Age band"]=="30+"),
   ("Scholarship",d["Scholarship holder"]==1),("No scholarship",d["Scholarship holder"]==0),("Fees up to date",d["Tuition fees up to date"]==1),("Fees overdue",d["Tuition fees up to date"]==0)]
v=[];n=[]
for l,m in g:
    s=d[m&(d.y==0)]; v.append((s.pred==0).mean()); n.append(len(s))
cols=[RED if x<0.65 else NAVY for x in v]
ax.barh(range(len(g))[::-1],v,color=cols)
for i,(x,nn) in enumerate(zip(v,n)): ax.text(x+.01,len(g)-1-i,f"{x:.2f} (n={nn})",va="center",fontsize=6.5)
ax.set_yticks(range(len(g))[::-1]); ax.set_yticklabels([l for l,_ in g],fontsize=7); ax.set_xlim(0,1.25); ax.set_xlabel("Dropout recall"); ax.set_title("Who is missed?",fontsize=8.5)
ax=axs[1]
bins=[0,.5,.6,.7,.8,.9,1.0]; d["cb"]=pd.cut(d.conf,bins)
e=d.groupby("cb",observed=True).err.agg(["mean","size"])
ax.bar(range(len(e)),e["mean"],color=NAVY)
for i,(m,s) in enumerate(zip(e["mean"],e["size"])): ax.text(i,m+.01,f"{m:.0%}",ha="center",fontsize=7)
ax.set_xticks(range(len(e))); ax.set_xticklabels(["≤.5","−.6","−.7","−.8","−.9","−1"],fontsize=7); ax.set_xlabel("Top predicted probability"); ax.set_ylabel("Error rate"); ax.set_title("Confidence vs errors",fontsize=8.5)
ax=axs[2]
cr=d.groupby("Course").agg(n=("err","size"),err=("err","mean")).query("n>=100").sort_values("err")
names={9500:"Nursing",9238:"Social service",8014:"Soc. serv. (eve.)",171:"Animation/MM design",9147:"Management",9070:"Comm. design",9254:"Tourism",9085:"Vet nursing",9773:"Journalism",9991:"Mgmt (eve.)",9670:"Advert./Mkt",9003:"Agronomy",9853:"Basic education",9119:"Informatics",9130:"Equinculture",9556:"Oral hygiene"}
cr=cr.tail(6) if False else cr
top=pd.concat([cr.head(3),cr.tail(4)])
ax.barh(range(len(top)),top.err,color=[RED if x>0.35 else NAVY for x in top.err])
ax.set_yticks(range(len(top))); ax.set_yticklabels([f"{names.get(i,i)}" for i in top.index],fontsize=6.8)
for i,(x,nn) in enumerate(zip(top.err,top.n)): ax.text(x+.005,i,f"{x:.0%} (n={nn})",va="center",fontsize=6.5)
ax.set_xlim(0,.62); ax.set_xlabel("Error rate"); ax.set_title("Best / worst courses",fontsize=8.5)
plt.tight_layout(); plt.savefig("fig/fig_errors.png"); plt.close()
print("ok")
