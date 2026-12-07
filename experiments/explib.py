import time, pickle, os
from common import *
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, recall_score, f1_score, precision_score, accuracy_score, roc_auc_score
from sklearn.base import clone

df, Xtr, Xte, ytr, yte, le = load()
CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
RATIO = 0.2/0.8
SC = {"f1": "f1_macro", "acc": "accuracy",
      "rec_D": make_scorer(recall_score, labels=[0], average="macro"),
      "rec_E": make_scorer(recall_score, labels=[1], average="macro"),
      "rec_G": make_scorer(recall_score, labels=[2], average="macro")}
STORE = "results.pkl"
R = pickle.load(open(STORE, "rb")) if os.path.exists(STORE) else {}

def ci(scores):
    s = np.asarray(scores); n = len(s)
    se = np.sqrt((1/n + RATIO) * s.var(ddof=1)); t = stats.t.ppf(.975, n-1)
    return s.mean(), s.mean()-t*se, s.mean()+t*se

def paired(a, b):
    d = np.asarray(a)-np.asarray(b); n = len(d)
    se = np.sqrt((1/n + RATIO) * d.var(ddof=1)); t = stats.t.ppf(.975, n-1)
    p = 2*stats.t.sf(abs(d.mean()/se), n-1) if se > 0 else 1.0
    return d.mean(), d.mean()-t*se, d.mean()+t*se, p, int((d > 0).sum())

def run(name, pipe, group, ncols=None):
    t = time.time()
    cvr = cross_validate(pipe, Xtr, ytr, cv=CV, scoring=SC, n_jobs=1)
    fit = clone(pipe).fit(Xtr, ytr)
    pred = fit.predict(Xte); proba = fit.predict_proba(Xte)
    ncols = fit[:-1].transform(Xte.iloc[:3]).shape[1]
    R[name] = dict(group=group, ncols=ncols, folds={k: cvr[f"test_{k}"] for k in SC},
                   test=dict(f1=f1_score(yte, pred, average="macro"), acc=accuracy_score(yte, pred),
                             rec_D=recall_score(yte, pred, labels=[0], average="macro"),
                             rec_E=recall_score(yte, pred, labels=[1], average="macro"),
                             rec_G=recall_score(yte, pred, labels=[2], average="macro"),
                             auc=roc_auc_score(yte, proba, multi_class="ovr")))
    pickle.dump(R, open(STORE, "wb"))
    m, lo, hi = ci(R[name]["folds"]["f1"])
    print(f"{name:55s} cols={ncols:3d} CV F1={m:.4f} [{lo:.3f},{hi:.3f}] test={R[name]['test']['f1']:.4f}  ({time.time()-t:.0f}s)", flush=True)
