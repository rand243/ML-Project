"""Pipeline components of Group 2 / Project 6 (Weeks 2-3), moved into a module so that the saved
joblib pipelines can be loaded by the Streamlit app.  Logic is unchanged from the notebooks;
the only addition is the `stage` argument of StudentFeatureBuilder (Sub-question 1)."""
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, TargetEncoder
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression

RANDOM_STATE = 42
CLASSES = ["Dropout", "Enrolled", "Graduate"]          # LabelEncoder order: 0, 1, 2

HIGH_CARD = ["Course", "Mother's qualification", "Father's qualification",
             "Mother's occupation", "Father's occupation"]
LOW_CARD = ["Marital status", "Application mode", "Previous qualification", "Nacionality"]
BINARY = ["Daytime/evening attendance", "Displaced", "Educational special needs", "Debtor",
          "Tuition fees up to date", "Gender", "Scholarship holder", "International",
          "No units enrolled"]
SEMESTERS = ["1st", "2nd"]
NZV_DROP = ("Educational special needs", "Nacionality", "International")


def high_card_cols(X):
    return [c for c in X.columns if c in HIGH_CARD]


def low_card_cols(X):
    return [c for c in X.columns if c in LOW_CARD]


def binary_cols(X):
    return [c for c in X.columns if c in BINARY]


def numeric_cols(X):
    not_numeric = HIGH_CARD + LOW_CARD + BINARY
    return [c for c in X.columns if c not in not_numeric]


def curricular_col(semester, kind):
    return f"Curricular units {semester} sem ({kind})"


def semester_columns(kinds, semesters=SEMESTERS):
    return [curricular_col(s, k) for s in semesters for k in kinds]


class StudentFeatureBuilder(BaseEstimator, TransformerMixin):
    """Row-wise feature engineering (no statistics learned from data, so no leakage).

    stage = "full"      : both semesters (Week 2/3 behaviour, end of first year)
            "semester1" : only first-semester results (2nd-semester columns removed)
            "enrolment" : only information known at enrolment (all curricular-unit columns removed)
    """

    def __init__(self, drop_cols=(), combine_semesters=False, log_cols=(), trajectory=None, stage="full"):
        self.drop_cols = drop_cols
        self.combine_semesters = combine_semesters
        self.log_cols = log_cols
        self.trajectory = trajectory
        self.stage = stage

    def fit(self, X, y=None):
        self.feature_names_out_ = np.array(self.transform(X).columns)
        return self

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_

    def transform(self, X):
        X = X.copy()
        if self.stage == "enrolment":
            X = X.drop(columns=[c for c in X.columns if c.startswith("Curricular units")])
            return X.drop(columns=[c for c in self.drop_cols if c in X.columns])
        sems = SEMESTERS if self.stage == "full" else ["1st"]
        if self.trajectory:
            for s in sems:
                enrolled = X[curricular_col(s, "enrolled")]
                approved = X[curricular_col(s, "approved")]
                X[f"{s} sem approval rate"] = (approved / enrolled.where(enrolled > 0)).fillna(0).clip(0, 1)
            if self.stage == "full":
                g1, g2 = X[curricular_col("1st", "grade")], X[curricular_col("2nd", "grade")]
                X["Mean grade"] = (g1 + g2) / 2
                X["Grade change (2nd - 1st)"] = g2 - g1
                X["No units enrolled"] = ((X[curricular_col("1st", "enrolled")] == 0) &
                                          (X[curricular_col("2nd", "enrolled")] == 0)).astype(int)
            else:
                X["No units enrolled"] = (X[curricular_col("1st", "enrolled")] == 0).astype(int)
            if self.trajectory == "replace":
                X = X.drop(columns=semester_columns(["approved"], sems))
                if self.stage == "full":
                    X = X.drop(columns=semester_columns(["grade"]))
        if self.combine_semesters:
            if self.stage == "full":
                X["Curricular units credited (total)"] = (X[curricular_col("1st", "credited")] +
                                                          X[curricular_col("2nd", "credited")])
                X["Curricular units enrolled (mean)"] = (X[curricular_col("1st", "enrolled")] +
                                                         X[curricular_col("2nd", "enrolled")]) / 2
                X = X.drop(columns=semester_columns(["credited", "enrolled"]))
        for col in self.log_cols:
            if col in X.columns:
                X[col] = np.log1p(X[col])
        if self.stage == "semester1":
            X = X.drop(columns=[c for c in X.columns if c.startswith("Curricular units 2nd")])
        return X.drop(columns=[c for c in self.drop_cols if c in X.columns])


def onehot_encoder():
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False)


def build_preprocessor(high_card="target"):
    numeric_branch = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    binary_branch = SimpleImputer(strategy="most_frequent")
    lowcard_branch = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", onehot_encoder())])
    if high_card == "target":
        highcard_branch = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                    ("encode", TargetEncoder(target_type="multiclass", cv=5,
                                                             random_state=RANDOM_STATE)),
                                    ("scale", StandardScaler())])
    else:
        highcard_branch = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                    ("encode", onehot_encoder())])
    return ColumnTransformer([("num", numeric_branch, numeric_cols),
                              ("bin", binary_branch, binary_cols),
                              ("lowcard", lowcard_branch, low_card_cols),
                              ("highcard", highcard_branch, high_card_cols)])


def l1_logistic(C):
    major, minor = (int(p) for p in sklearn.__version__.split(".")[:2])
    l1_kwargs = {"l1_ratio": 1.0} if (major, minor) >= (1, 8) else {"penalty": "l1"}
    return LogisticRegression(solver="saga", C=C, class_weight="balanced", max_iter=5000,
                              random_state=RANDOM_STATE, **l1_kwargs)


def week2_pipeline(model, select="l1", high_card="target", stage="full", trajectory="replace",
                   combine=True, l1_C=0.05):
    """features -> preprocess -> select (L1) -> model.  Arguments other than `model` exist for the
    ablation study (Section 6 of the report) and for the early-prediction stages."""
    features = StudentFeatureBuilder(drop_cols=NZV_DROP, combine_semesters=combine,
                                     trajectory=trajectory, stage=stage)
    selector = SelectFromModel(l1_logistic(C=l1_C)) if select == "l1" else "passthrough"
    return Pipeline([("features", features),
                     ("preprocess", build_preprocessor(high_card)),
                     ("select", selector),
                     ("model", model)])
