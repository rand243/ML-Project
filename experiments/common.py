import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from features import *

def load():
    df = pd.read_csv("data.csv", sep=";"); df.columns = df.columns.str.strip()
    X = df.drop(columns="Target"); y_text = df["Target"]
    Xtr, Xte, ytr_t, yte_t = train_test_split(X, y_text, test_size=0.20, stratify=y_text, random_state=RANDOM_STATE)
    le = LabelEncoder().fit(y_text)
    ytr = pd.Series(le.transform(ytr_t), index=ytr_t.index); yte = pd.Series(le.transform(yte_t), index=yte_t.index)
    return df, Xtr, Xte, ytr, yte, le
RF_PARAMS = dict(n_estimators=200, min_samples_leaf=1, max_features=0.3, max_depth=None)
def rf(**kw):
    from sklearn.ensemble import RandomForestClassifier
    p = dict(RF_PARAMS); p.update(kw)
    return RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1, **p)
