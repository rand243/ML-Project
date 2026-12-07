"""Student outcome early-warning app (Group 2, Project 6, Week 4).
Loads the saved sklearn pipelines (feature engineering + encoding + L1 selection + Random Forest)
so that the app applies exactly the same steps as in training."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

import features  # noqa: F401  (needed so joblib can unpickle StudentFeatureBuilder & column selectors)
from features import CLASSES

HERE = Path(__file__).parent
MODELS = HERE / "models"

st.set_page_config(page_title="Student outcome early warning", page_icon="🎓", layout="wide")


@st.cache_resource
def load_all():
    pipes = {s: joblib.load(MODELS / f"pipe_{s}.joblib") for s in ["enrolment", "semester1", "full"]}
    info = json.load(open(MODELS / "defaults.json"))
    return pipes, info["defaults"], info["meta"]


PIPES, DEFAULTS, META = load_all()

# ---------------------------------------------------------------- readable labels (UCI variable dictionary)
COURSE = {33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design",
          8014: "Social Service (evening)", 9003: "Agronomy", 9070: "Communication Design",
          9085: "Veterinary Nursing", 9119: "Informatics Engineering", 9130: "Equinculture",
          9147: "Management", 9238: "Social Service", 9254: "Tourism", 9500: "Nursing",
          9556: "Oral Hygiene", 9670: "Advertising and Marketing Management",
          9773: "Journalism and Communication", 9853: "Basic Education", 9991: "Management (evening)"}
APP_MODE = {1: "1st phase - general contingent", 2: "Ordinance 612/93", 5: "1st phase - Azores contingent",
            7: "Holders of other higher courses", 10: "Ordinance 854-B/99", 15: "International student (bachelor)",
            16: "1st phase - Madeira contingent", 17: "2nd phase - general contingent",
            18: "3rd phase - general contingent", 26: "Ordinance 533-A/99 (b2)", 27: "Ordinance 533-A/99 (b3)",
            39: "Over 23 years old", 42: "Transfer", 43: "Change of course",
            44: "Technological specialization diploma holders", 51: "Change of institution/course",
            53: "Short cycle diploma holders", 57: "Change of institution/course (international)"}
PREV_QUAL = {1: "Secondary education", 2: "Bachelor's degree", 3: "Degree", 4: "Master's", 5: "Doctorate",
             6: "Frequency of higher education", 9: "12th year not completed", 10: "11th year not completed",
             12: "Other - 11th year", 14: "10th year", 15: "10th year not completed",
             19: "Basic education 3rd cycle", 38: "Basic education 2nd cycle",
             39: "Technological specialization course", 40: "Higher education (1st cycle)",
             42: "Professional higher technical course", 43: "Master (2nd cycle)"}
MARITAL = {1: "Single", 2: "Married", 3: "Widower", 4: "Divorced", 5: "Facto union", 6: "Legally separated"}


def label(d, code):
    return f"{d.get(code, 'Code')} ({code})" if code in d else f"Code {code}"


def select_code(title, codes, mapping, default, key):
    codes = list(codes)
    idx = codes.index(default) if default in codes else 0
    return st.selectbox(title, codes, index=idx, format_func=lambda c: label(mapping, c), key=key)


CODES = json.load(open(MODELS / "codes.json"))

# ---------------------------------------------------------------- header
st.title("🎓 Student outcome early-warning tool")
st.caption("MSc Machine Learning group project · Group 2 / Project 6 · Dataset: Portalegre Polytechnic "
           "(Realinho et al., 2022). Decision support for academic advisers, **not** an automatic decision.")

stage_label = st.radio(
    "What do you already know about the student?",
    ["At enrolment (before any results)", "After semester 1", "After semester 2 (end of first year)"],
    index=2, horizontal=True)
STAGE = {"At enrolment (before any results)": "enrolment", "After semester 1": "semester1",
         "After semester 2 (end of first year)": "full"}[stage_label]
st.info(f"Model used: **{STAGE}** stage. Held-out test macro-F1 = **{META[STAGE]['test_f1']:.2f}** "
        "(more information → more reliable predictions; the enrolment-only model is weak).")

# ---------------------------------------------------------------- example students (test-set rows, see slides)
EXAMPLES = {
    "— type my own values —": {},
    "Example A: test row 4384 (true Dropout, caught by the model)": {
        "age": 27, "gender": 0, "marital": 2, "scholar": 0, "debtor": 0, "tuition": 0, "course": 9238,
        "admgrade": 139.4, "prevgrade": 145.0, "apporder": 1, "mq": 37, "fq": 34, "mo": 9, "fo": 7,
        "e1": 6, "ap1": 2, "g1": 11.0, "ev1": 12, "e2": 6, "ap2": 4, "g2": 10.5, "ev2": 14},
    "Example B: test row 2117 (true Dropout, missed by the model)": {
        "age": 18, "gender": 0, "marital": 1, "scholar": 0, "debtor": 0, "tuition": 1, "course": 9500,
        "admgrade": 142.3, "prevgrade": 141.0, "apporder": 5, "displaced": 1, "mq": 38, "fq": 38, "mo": 9, "fo": 9,
        "e1": 8, "ap1": 8, "g1": 12.83, "ev1": 8, "e2": 8, "ap2": 8, "g2": 12.83, "ev2": 8},
}
ex_name = st.selectbox("Load an example", list(EXAMPLES))
ex = EXAMPLES[ex_name]
SFX = str(list(EXAMPLES).index(ex_name))   # new widget keys per example, so the form refreshes


def g(key, default):
    return ex.get(key, default)


# ---------------------------------------------------------------- form
with st.form("student"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Student")
        age = st.number_input("Age at enrolment", 17, 70, int(g("age", 20)), key="age" + SFX)
        gender = st.selectbox("Gender", [0, 1], index=int(g("gender", 0)), format_func=lambda v: ["Female", "Male"][v])
        marital = select_code("Marital status", CODES["Marital status"], MARITAL, g("marital", 1), "marital" + SFX)
        displaced = st.checkbox("Displaced (lives away from home)", value=bool(g("displaced", DEFAULTS["Displaced"])), key="disp" + SFX)
    with c2:
        st.subheader("Admission")
        course_codes = [c for c in CODES["Course"]]
        course = select_code("Course", course_codes, COURSE, g("course", 9500), "course" + SFX)
        evening = st.selectbox("Attendance", [1, 0], format_func=lambda v: "Daytime" if v == 1 else "Evening")
        appmode = select_code("Application mode", CODES["Application mode"], APP_MODE, 1, "appmode" + SFX)
        apporder = st.number_input("Application order (0 = first choice)", 0, 9, int(g("apporder", 0)), key="ao" + SFX)
        prevq = select_code("Previous qualification", CODES["Previous qualification"], PREV_QUAL, 1, "prevq" + SFX)
        prevgrade = st.number_input("Previous qualification grade (0-200)", 0.0, 200.0,
                                    float(g("prevgrade", DEFAULTS["Previous qualification (grade)"])), 0.5, key="pg" + SFX)
        admgrade = st.number_input("Admission grade (0-200)", 0.0, 200.0, float(g("admgrade", DEFAULTS["Admission grade"])), 0.5, key="ag" + SFX)
    with c3:
        st.subheader("Finances")
        tuition = st.selectbox("Tuition fees up to date?", [1, 0], index=1 - int(g("tuition", 1)),
                               format_func=lambda v: "Yes" if v == 1 else "No")
        scholar = st.selectbox("Scholarship holder?", [0, 1], index=int(g("scholar", 0)),
                               format_func=lambda v: "Yes" if v == 1 else "No")
        debtor = st.selectbox("Debtor?", [0, 1], index=int(g("debtor", 0)), format_func=lambda v: "Yes" if v == 1 else "No")
        with st.expander("Family background and macro-economy (optional)"):
            st.caption("Left at the most common value of the training data unless changed. "
                       "These inputs have very small influence on the prediction (see SHAP in the report).")
            mq = st.selectbox("Mother's qualification (UCI code)", CODES["Mother's qualification"],
                              index=CODES["Mother's qualification"].index(int(g("mq", DEFAULTS["Mother's qualification"]))), key="mq" + SFX)
            fq = st.selectbox("Father's qualification (UCI code)", CODES["Father's qualification"],
                              index=CODES["Father's qualification"].index(int(g("fq", DEFAULTS["Father's qualification"]))), key="fq" + SFX)
            mo = st.selectbox("Mother's occupation (UCI code)", CODES["Mother's occupation"],
                              index=CODES["Mother's occupation"].index(int(g("mo", DEFAULTS["Mother's occupation"]))), key="mo" + SFX)
            fo = st.selectbox("Father's occupation (UCI code)", CODES["Father's occupation"],
                              index=CODES["Father's occupation"].index(int(g("fo", DEFAULTS["Father's occupation"]))), key="fo" + SFX)
            unemp = st.number_input("Unemployment rate (%)", 5.0, 20.0, float(DEFAULTS["Unemployment rate"]), 0.1, key="un" + SFX)

    sem = {}
    for s, k in [("1st", "1"), ("2nd", "2")]:
        needed = STAGE == "full" or (STAGE == "semester1" and s == "1st")
        if not needed:
            continue
        st.subheader(f"Results of the {s} semester")
        a, b, c, d_, e = st.columns(5)
        enr = a.number_input("Units enrolled", 0, 30, int(g(f"e{k}", 6)), key=f"enr{k}" + SFX)
        app = b.number_input("Units approved", 0, 30, int(g(f"ap{k}", 5)), key=f"app{k}" + SFX)
        grd = c.number_input("Average grade (0-20)", 0.0, 20.0, float(g(f"g{k}", 12.0)), 0.1, key=f"grd{k}" + SFX)
        evl = d_.number_input("Evaluations taken", 0, 50, int(g(f"ev{k}", 7)), key=f"evl{k}" + SFX)
        cre = e.number_input("Units credited", 0, 30, 0, key=f"cre{k}" + SFX)
        wo = st.number_input(f"Units without evaluation ({s} sem.)", 0, 30, 0, key=f"wo{k}" + SFX)
        sem[s] = dict(enrolled=enr, approved=app, grade=grd, evaluations=evl, credited=cre, wo=wo)
    submitted = st.form_submit_button("Predict", type="primary")

# ---------------------------------------------------------------- predict + explain
if submitted:
    row = dict(DEFAULTS)
    row.update({"Marital status": marital, "Application mode": appmode, "Application order": apporder,
                "Course": course, "Daytime/evening attendance": evening, "Previous qualification": prevq,
                "Previous qualification (grade)": prevgrade, "Mother's qualification": mq,
                "Father's qualification": fq, "Mother's occupation": mo, "Father's occupation": fo,
                "Admission grade": admgrade, "Displaced": int(displaced), "Debtor": debtor,
                "Tuition fees up to date": tuition, "Gender": gender, "Scholarship holder": scholar,
                "Age at enrollment": age, "Unemployment rate": unemp})
    for s, v in sem.items():
        row.update({f"Curricular units {s} sem (credited)": v["credited"],
                    f"Curricular units {s} sem (enrolled)": v["enrolled"],
                    f"Curricular units {s} sem (evaluations)": v["evaluations"],
                    f"Curricular units {s} sem (approved)": v["approved"],
                    f"Curricular units {s} sem (grade)": v["grade"],
                    f"Curricular units {s} sem (without evaluations)": v["wo"]})
    # column order = training order; unused columns (e.g. 2nd semester at "semester1" stage) keep training defaults
    X = pd.DataFrame([row])[list(DEFAULTS.keys())]

    pipe = PIPES[STAGE]
    proba = pipe.predict_proba(X)[0]
    pred = int(np.argmax(proba))
    drop_p = proba[0]

    left, right = st.columns([1, 1.4])
    with left:
        st.subheader("Prediction")
        color = {0: "#d1495b", 1: "#edae49", 2: "#1b998b"}[pred]
        st.markdown(f"<div style='padding:14px;border-radius:10px;background:{color}22;border-left:6px solid {color}'>"
                    f"<span style='font-size:26px;font-weight:700'>{CLASSES[pred]}</span><br>"
                    f"<span>confidence {proba[pred]:.0%}</span></div>", unsafe_allow_html=True)
        st.write("")
        st.bar_chart(pd.DataFrame({"probability": proba}, index=CLASSES), horizontal=True, color="#1f3a5f")
        if proba[pred] < 0.6:
            st.warning("Low confidence (< 60%): in our error analysis about 4 in 10 predictions at this level are wrong. "
                       "Treat the result as unclear and look at the student's file.")
        if pred == 2 and STAGE != "enrolment":
            st.caption("A 'Graduate' prediction means *no academic or financial warning signs in the data*, "
                       "not a guarantee: 11% of true dropouts look like graduates in this data.")
        if STAGE == "enrolment":
            st.caption("Enrolment-only predictions are weak (macro-F1 ≈ 0.56). Use them only for a first rough screening.")

    with right:
        st.subheader("Why? SHAP explanation")
        prep = pipe[:-1]
        Xt = prep.transform(X)
        names = []
        for n in prep.get_feature_names_out():
            branch, col = n.split("__", 1)
            if branch == "highcard":
                base, k = col.rsplit("_", 1)
                names.append(f"{base} ({CLASSES[int(k)]} rate)")
            else:
                names.append(col)
        ct = pipe.named_steps["preprocess"]
        Z = ct.transform(pipe.named_steps["features"].transform(X)).astype(float)
        for branch in ("num", "highcard"):
            sl = ct.output_indices_[branch]
            Z[:, sl] = ct.named_transformers_[branch].named_steps["scale"].inverse_transform(Z[:, sl])
        sel = pipe.named_steps["select"]
        Zd = Z[:, sel.get_support()] if sel != "passthrough" else Z
        explainer = shap.TreeExplainer(pipe.named_steps["model"])
        sv = explainer(pd.DataFrame(Xt, columns=names))
        exp = shap.Explanation(values=sv.values[0, :, 0], base_values=sv.base_values[0, 0],
                               data=Zd[0], feature_names=names)
        fig = plt.figure()
        shap.plots.waterfall(exp, max_display=10, show=False)
        fig.set_size_inches(7.5, 4.6)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Waterfall for the **Dropout** probability: red bars push the risk up, blue bars push it down, "
                   "starting from the average (≈ 0.33) to this student's value. SHAP shows what the model uses, "
                   "not why students leave.")

        order = np.argsort(-np.abs(exp.values))[:3]
        st.markdown("**In plain words:**")
        YESNO = {"Tuition fees up to date": ("No", "Yes"), "Debtor": ("No", "Yes"),
                 "Scholarship holder": ("No", "Yes"), "No units enrolled": ("No", "Yes"),
                 "Gender": ("Female", "Male")}
        for i in order:
            direction = "raises" if exp.values[i] > 0 else "lowers"
            if names[i] in YESNO:
                shown = YESNO[names[i]][int(round(Zd[0, i]))]
            else:
                shown = f"{Zd[0, i]:.2f}"
            st.markdown(f"- **{names[i]}** = {shown} {direction} the dropout probability by "
                        f"{abs(exp.values[i]):.2f}.")

st.divider()
st.caption("Model: Random Forest inside a scikit-learn Pipeline (engineered semester features, target encoding of "
           "high-cardinality codes, L1 selection). Trained on 3,539 students; see the technical report for limits. "
           "Fields that are not asked are filled with the training median/mode.")
