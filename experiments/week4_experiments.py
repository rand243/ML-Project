"""Re-runs every Week 4 experiment (about 15 min on one CPU core). Needs data.csv (UCI file, ';' separated) in this folder.
Results are stored in results.pkl; figures with figs.py; error analysis numbers are printed by error_analysis.py."""
from explib import *
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA

LR = lambda: LogisticRegression(class_weight="balanced", max_iter=5000)
def with_pca(p, var):
    steps = list(p.steps); steps.insert(3, ("reduce", PCA(n_components=var, random_state=RANDOM_STATE)))
    return Pipeline(steps)

# Sub-question 1: information stages
for stage in ["enrolment", "semester1", "full"]:
    run(f"S1|{stage}|RF|L1", week2_pipeline(rf(), stage=stage), "stage")
    run(f"S1|{stage}|RF|noselect", week2_pipeline(rf(), select=None, stage=stage), "stage")
    run(f"S1|{stage}|LR|L1", week2_pipeline(LR(), stage=stage), "stage")
# Ablation (Section 6)
run("AB|+PCA 90% variance", with_pca(week2_pipeline(rf()), 0.90), "ablation")
run("AB|One-hot instead of target encoding", week2_pipeline(rf(), high_card="onehot"), "ablation")
run("AB|No trajectory features", week2_pipeline(rf(), trajectory=None), "ablation")
run("AB|Default RF hyperparameters", week2_pipeline(rf(n_estimators=100, max_features="sqrt")), "ablation")
run("AB|No class weighting", week2_pipeline(RandomForestClassifier(class_weight=None, random_state=RANDOM_STATE, n_jobs=1, **RF_PARAMS)), "ablation")
raw = Pipeline([("features", StudentFeatureBuilder()), ("preprocess", build_preprocessor("onehot")), ("select", "passthrough"), ("model", rf())])
run("AB|No feature engineering, no selection (raw 36, one-hot)", raw, "ablation")
# Primary question: L1 sweep and PCA sweep with the random forest
for C in [0.005, 0.01, 0.02, 0.1, 0.5]:
    run(f"SW|L1 C={C}", week2_pipeline(rf(), l1_C=C), "sweep_l1")
for v in [0.80, 0.95, 0.99]:
    run(f"SW|PCA {int(v*100)}% variance", with_pca(week2_pipeline(rf()), v), "sweep_pca")
