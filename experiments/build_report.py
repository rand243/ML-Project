import re
import numpy as np
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle,
                                Image as RLImage, KeepTogether, PageBreak)
from explib import R, ci, paired

# ====== EDIT THESE TWO LINES AFTER DEPLOYING, THEN RUN:  python3 build_report.py ======
APP_URL = "https://REPLACE-WITH-YOUR-APP.streamlit.app"
REPO_URL = "https://github.com/REPLACE-WITH-YOUR-REPO"
# =======================================================================================
OUT = "Group2_ProjectNumber6_Week4_TechnicalReport.pdf"
NAVY = colors.HexColor("#1f3a5f")

body = ParagraphStyle("body", fontName="Times-Roman", fontSize=10, leading=12.6, alignment=TA_JUSTIFY, spaceAfter=5)
h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=NAVY, spaceBefore=9, spaceAfter=4)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10, leading=12.5, textColor=NAVY, spaceBefore=5, spaceAfter=2)
cap = ParagraphStyle("cap", fontName="Times-Italic", fontSize=8.6, leading=10.4, alignment=TA_JUSTIFY, spaceBefore=2, spaceAfter=7)
title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=16, leading=20, alignment=TA_CENTER, textColor=NAVY, spaceAfter=4)
auth = ParagraphStyle("auth", fontName="Helvetica", fontSize=9, leading=11.5, alignment=TA_CENTER, spaceAfter=2)
abst = ParagraphStyle("abst", parent=body, fontSize=9.4, leading=11.8, leftIndent=18, rightIndent=18)
ref = ParagraphStyle("ref", fontName="Times-Roman", fontSize=8.8, leading=10.8, leftIndent=16, firstLineIndent=-16, spaceAfter=2.5)
tc = ParagraphStyle("tc", fontName="Helvetica", fontSize=7, leading=8.4, alignment=TA_CENTER)
tl = ParagraphStyle("tl", fontName="Helvetica", fontSize=7, leading=8.4)
tb = ParagraphStyle("tb", fontName="Helvetica-Bold", fontSize=7, leading=8.4, alignment=TA_CENTER)

story = []
P = lambda t, s=body: story.append(Paragraph(t, s))
H1 = lambda t: story.append(Paragraph(t, h1))
H2 = lambda t: story.append(Paragraph(t, h2))
W = A4[0] - 4.2 * cm


def fig(path, caption, width=None, keep=True):
    w, h = Image.open(path).size
    width = width or W
    img = RLImage(path, width=width, height=width * h / w)
    story.append(KeepTogether([img, Paragraph(caption, cap)]) if keep else img)


def table(data, colw, header_rows=1, align_first_left=True, extra=None, caption=None):
    rows = []
    for r_i, row in enumerate(data):
        new = []
        for c_i, cell in enumerate(row):
            if r_i < header_rows:
                new.append(Paragraph(str(cell), tb))
            else:
                new.append(Paragraph(str(cell), tl if (c_i == 0 and align_first_left) else tc))
        rows.append(new)
    t = Table(rows, colWidths=colw, repeatRows=header_rows)
    st = [("BACKGROUND", (0, 0), (-1, header_rows - 1), colors.HexColor("#dfe7f1")),
          ("LINEBELOW", (0, 0), (-1, header_rows - 1), 0.6, NAVY), ("LINEABOVE", (0, 0), (-1, 0), 0.8, NAVY),
          ("LINEBELOW", (0, -1), (-1, -1), 0.8, NAVY), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if extra:
        st += extra
    t.setStyle(TableStyle(st))
    items = [t] + ([Paragraph(caption, cap)] if caption else [])
    story.append(KeepTogether(items))


def f3(x): return f"{x:.3f}"


# ------------------------------------------------------------------------------------------ TITLE + ABSTRACT
story.append(Paragraph("How Few Features Are Enough? Feature Reduction and Early Prediction of "
                       "Student Dropout with an Explainable Random Forest", title))
story.append(Paragraph("Group 2 · Project 6 · MSc Machine Learning Group Project · Week 4 Technical Report", auth))
story.append(Paragraph("Valiulla Sanzhar (26MD0315, Feature Engineer) · Kim Sergey (26MD0623, Modelling and Deployment Lead) · "
                       "Saparkhan Laura (26MD0344, Report Lead)", auth))
story.append(Spacer(1, 6))

H1("1. Abstract")
ABSTRACT = ("Early-warning systems for student dropout should ask advisers for as little information as possible, yet it is unclear "
            "how far the inputs can be reduced before predictions deteriorate. Using the Portalegre dataset (4,424 students; "
            "Graduate, Dropout, Enrolled) we ask at which number of features, or PCA variance threshold, macro-F1 begins to fall, "
            "and how early outcomes can be predicted. Engineering, target encoding, L1 selection and the classifier sit in one "
            "scikit-learn pipeline, evaluated with 3×5-fold stratified cross-validation and a held-out test set. Supervised selection "
            "cut 106 one-hot columns to 24–32 without measurable loss (random forest: CV macro-F1 0.726, test 0.711); a significant loss "
            "appeared only near seven columns. PCA lowered macro-F1 at every threshold (−0.035 to −0.068). Predictions from enrolment data "
            "alone are weak (0.57), and after semester 1 remain 0.039 below the full-year model, so neither comes within 0.02. "
            "Ablation shows class weighting protects the Enrolled class, while most other components are within noise. "
            "The model is deployed as a Streamlit app that returns the prediction and a SHAP explanation at three information stages.")
assert len(ABSTRACT.split()) <= 200, len(ABSTRACT.split())
P(ABSTRACT, abst)

# ------------------------------------------------------------------------------------------ INTRODUCTION
H1("2. Introduction")
P("Academic dropout is costly for students and institutions, and support usually arrives only after a student has already "
  "disengaged. A predictive tool is useful in practice only if it is fed by information that advisers can collect early and "
  "cheaply, so asking for redundant inputs defeats its purpose. The open question is how many features can be removed, and "
  "how early the prediction can be made, before performance starts to suffer.")
P("Andrade-Girón et al. [1] reviewed 23 dropout-prediction studies and found that supervised classifiers, especially random "
  "forests, dominate the field, with incomplete reporting and limited interpretability as recurring weaknesses. On the dataset "
  "used here [2], Mincevičius [3] found logistic regression and random forest to be the strongest of six classifiers. "
  "Zapata-Medina et al. [4] compared five feature-selection techniques for middle- and high-school dropout and reported an "
  "improvement of roughly 5% in the F-score of the best model, depending on the technique. As far as we could establish, these "
  "studies do not locate the point at which removing features starts to hurt, nor test whether the reduction method, the encoding "
  "of high-cardinality categorical codes, or a restriction to early-available information moves that point.")
P("<b>Research question (restated from the Week 1 proposal).</b> Does reducing the number of features of the Portalegre dataset "
  "through collinearity-aware selection (VIF filtering, L1 selection, RFECV) or PCA degrade macro-F1 for predicting Graduate, "
  "Dropout and Enrolled, and if so at what number of features or variance threshold does performance start to deteriorate? "
  "<b>Sub-question 1:</b> do enrolment-time variables, alone or with first-semester results, reach macro-F1 within 0.02 of the full "
  "model? <b>Sub-question 2:</b> does one-hot versus target encoding of categorical variables change how many variables can be "
  "dropped? Compared with the proposal, we replaced the planned nested repeated cross-validation by a single stratified 5-fold "
  "protocol in Week 3 (to match the course rubric) and returned to 3×5-fold repeated cross-validation in this report, where it "
  "narrows the confidence intervals; RFECV and VIF filtering were evaluated in Week 2 and are not part of the final pipeline.")
P("<b>Data.</b> The Portalegre dataset contains 4,424 undergraduate records, 36 features and the target (Graduate 2,209 = 49.9%, "
  "Dropout 1,421 = 32.1%, Enrolled 794 = 17.9%), with no missing values or duplicates. Because a majority-class predictor reaches "
  "49.9% accuracy but only about 0.22 macro-F1, we use macro-F1 and per-class recall throughout. "
  "<b>Contribution.</b> Unlike notebooks that tune classifiers on all features, we treat feature reduction as the object of study: "
  "we report macro-F1 across the whole range of retained features and PCA thresholds with corrected confidence intervals, test "
  "three information stages (Sub-question 1), quantify each pipeline component by ablation, analyse where the model fails, and "
  "deliver the result as a deployed tool with per-student explanations.")

# ------------------------------------------------------------------------------------------ DATA & FE
H1("3. Data and Feature Engineering")
P("All analysis was done on a stratified 80/20 split (3,539 training and 885 test students, random_state = 42) made before any "
  "inspection of the data; the test set was used only for the final scores. The dataset stores every categorical variable as "
  "an integer code, so types were assigned by hand: five high-cardinality nominal codes (Course and the parents' qualification "
  "and occupation, 17 to 46 levels), four low-cardinality nominal codes, eight binary variables and 19 numeric or ordinal variables. "
  "One-hot encoding with rare levels (below 1%) pooled gives 106 columns for the 36 raw features, against up to 189 in plain one-hot encoding.")
P("Feature decisions were made with a rule fixed in advance: accept a step if it raises the paired cross-validated macro-F1, or "
  "if the loss is within 0.005, the confidence interval of the difference contains zero and the model becomes simpler. "
  "Three near-zero-variance variables (Educational special needs, Nacionality and International, the last being an exact copy "
  "of Nacionality ≠ Portuguese) were removed. The correlated first- and second-semester pairs (r = 0.84–0.95) were handled by "
  "domain knowledge instead of automatic deletion: credited and enrolled units were combined into a total and a mean, and the "
  "approved-units and grade pairs were replaced by <i>trajectory features</i> (approval rate per semester, grade change, a flag for "
  "no enrolled units). Graduates pass about 90% of their units in both semesters, dropouts 38% and then 29%, and the grades of dropouts "
  "fall by 1.4 points between semesters. An automatic VIF filter was rejected because it removed the most predictive columns "
  "(threshold 10: −0.007; threshold 5: −0.034, p = 0.001), and a log transform of skewed counts was rejected because the "
  "extreme values are informative. Parents' occupations (r = 0.91 on the codes) were kept, since the correlation is an artefact of "
  "shared 'other/blank' codes (0.48 without them; Cramér's V = 0.59). The five high-cardinality codes were target-encoded with "
  "cross-fitting (three columns per variable for the three classes), which cut the preprocessed width from 101 to 58 columns without "
  "a measurable change in macro-F1 (Δ = −0.002 for logistic regression).")
P("<b>Feature selection.</b> L1-regularised logistic regression (C = 0.05) keeps 32 of the 58 columns, and RFECV with a random forest keeps 56, "
  "with a curve that is flat from about 16 to 58 features; every column chosen by L1 is also chosen by RFECV. We kept L1, which "
  "scored best with half the columns. <b>Final feature set:</b> 32 columns, comprising 13 numeric columns (the two approval rates, grade change, "
  "evaluations taken, units without evaluation, credited and enrolled units, admission and previous grades, age, unemployment rate, application order), "
  "five binary columns (fees up to date, debtor, scholarship, gender and the 'no units enrolled' flag), two one-hot levels (change of course, "
  "secondary education) and 12 target-encoded columns (course and parental background). Table 1 and Figure 1 give the answer to the primary research question for the final random forest.")

rows = [["Reduction", "Columns", "CV macro-F1 (95% CI)", "Δ vs 32-col. L1", "p"]]
ref_k = "S1|full|RF|L1"
order = [("No selection", "S1|full|RF|noselect"), ("L1, C = 0.5", "SW|L1 C=0.5"), ("L1, C = 0.1", "SW|L1 C=0.1"),
         ("L1, C = 0.05 (final)", ref_k), ("L1, C = 0.02", "SW|L1 C=0.02"), ("L1, C = 0.01", "SW|L1 C=0.01"),
         ("L1, C = 0.005", "SW|L1 C=0.005"), ("PCA 99% variance", "SW|PCA 99% variance"), ("PCA 95% variance", "SW|PCA 95% variance"),
         ("PCA 90% variance", "AB|+PCA 90% variance"), ("PCA 80% variance", "SW|PCA 80% variance")]
sig_rows = []
for i, (lab, k) in enumerate(order, 1):
    m, lo, hi = ci(R[k]["folds"]["f1"])
    if k == ref_k:
        rows.append([lab, R[k]["ncols"], f"{m:.3f} [{lo:.3f}, {hi:.3f}]", "reference", "-"])
    else:
        d = paired(R[k]["folds"]["f1"], R[ref_k]["folds"]["f1"])
        rows.append([lab, R[k]["ncols"], f"{m:.3f} [{lo:.3f}, {hi:.3f}]", f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]", f"{d[3]:.3f}"])
        if d[3] < 0.05:
            sig_rows.append(i)
extra = [("TEXTCOLOR", (3, r), (4, r), colors.HexColor("#b3202f")) for r in sig_rows]
table(rows, [3.7 * cm, 1.5 * cm, 4.2 * cm, 4.4 * cm, 1.4 * cm], extra=extra,
      caption="<b>Table 1.</b> Primary research question for the tuned random forest (3×5-fold stratified CV on the training set, "
              "Nadeau–Bengio corrected 95% CIs [7], paired differences on identical folds). Red: p &lt; 0.05. 'Columns' is the width "
              "entering the classifier after fitting on the full training set.")
fig("fig/fig_rq_curve.png", "<b>Figure 1.</b> Macro-F1 against the number of columns entering the classifier. Supervised selection is flat "
    "down to about 24 columns and falls significantly only near seven; PCA is below the full model at every variance threshold. "
    "The grey curve is the Week 2 logistic-regression sweep.", width=W * 0.80)

# ------------------------------------------------------------------------------------------ METHODOLOGY
H1("4. Methodology")
P("<b>Pipeline design.</b> Every experiment is a single scikit-learn pipeline [9]: <i>features</i> (row-wise engineering that learns "
  "nothing from the data) → <i>preprocess</i> (ColumnTransformer: median imputation and scaling for numeric columns, "
  "most-frequent imputation for binary columns, one-hot for low-cardinality codes, imputation, cross-fitted target encoding [8] and scaling "
  "for high-cardinality codes) → <i>select</i> (L1 logistic regression, C = 0.05, class-weighted) → <i>model</i>. "
  "Nothing is fitted outside the pipeline, so in every fold the imputers, encoders, selector and classifier are re-fitted on "
  "the training part only. Imputers are retained although the data has no missing values, because the app lets advisers leave "
  "fields at their defaults.")
P("<b>Model selection.</b> Four classifiers were compared, following the proposal: a class-weighted logistic regression as the linear "
  "baseline (with a pure-default version to show the effect of class weights), a random forest [5] and an RBF support vector machine as "
  "intermediate models, and XGBoost [10] as the advanced model. A forest captures thresholds and interactions such as 'low approval rate "
  "and fees in arrears' without scaling and was the strongest family in earlier work on this data [3]; the SVM tests whether any gain comes "
  "from non-linearity in general or from tree-style splits. Class imbalance is handled by balanced class weights (balanced sample weights "
  "for XGBoost), and the tuning metric is macro-F1 so that the minority Enrolled class counts as much as the two large classes.")
P("<b>Tuning and cross-validation.</b> Random forest (20 of 54 combinations) and XGBoost (40 of 675 combinations, number of trees by "
  "nested early stopping) were tuned by RandomizedSearchCV and the SVM (all 12 combinations) by GridSearchCV, with parameters addressed "
  "as <i>model__name</i> so that tuning happens inside the pipeline. All Week 3 model comparisons use an explicit "
  "StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42) on the training set, the same five folds for every model so that "
  "differences are paired. For this report we added RepeatedStratifiedKFold (5 folds × 3 repeats = 15 folds, random_state = 42) for the "
  "primary question, the information stages, the sweeps and the ablation, and quote Nadeau–Bengio corrected confidence intervals [7], because "
  "folds that share training data make a naive standard error too small. Tuned hyperparameters were kept fixed in these "
  "later experiments (random forest: 200 trees, unlimited depth, min_samples_leaf = 1, max_features = 0.3), so they do not "
  "contribute extra selection bias. The test set (885 students) was used only to report scores.")

# ------------------------------------------------------------------------------------------ RESULTS
H1("5. Results")
P("Table 2 reports all models on all metrics, with cross-validation scores (mean ± SD over five folds) next to the held-out test scores. "
  "<b>The best configuration is the tuned random forest</b> inside the Week 2 pipeline: CV macro-F1 0.726 ± 0.015 and test macro-F1 0.711. "
  "This improves on the class-weighted logistic-regression baseline (0.715 CV, 0.697 test) by +0.011 on CV and +0.014 on the test set. "
  "In the 3×5-fold protocol the gain is +0.013 (95% CI +0.002 to +0.025, p = 0.029, random forest ahead in 14 of 15 folds), so with the "
  "narrower intervals the improvement is small but now distinguishable from zero. XGBoost (0.722 nested CV, 0.704 test) and the SVM "
  "(0.710, 0.690) did not beat the forest, and the five-fold comparison alone could not separate any tuned model from the baseline "
  "(all p ≥ 0.2). The pure-default logistic regression has the highest accuracy (0.775 CV) but the lowest macro-F1 (0.696), because "
  "without class weights it gives up the Enrolled class (CV recall 0.36 against 0.62; the one significant difference of the five-fold "
  "comparison, p &lt; 0.001). Tuning mattered most for XGBoost (+0.022, from poor defaults for 3,539 students) and least for the forest (+0.005).")

M = [("Accuracy", "acc"), ("Macro-P", "mp"), ("Macro-R", "mr"), ("Macro-F1", "f1"), ("F1 Drop.", "fd"), ("F1 Enrol.", "fe"), ("F1 Grad.", "fg"), ("ROC-AUC", "roc"), ("PR-AUC", "pr")]
T = {
    "LR baseline": ["0.756 ± 0.014|0.731", "0.718 ± 0.018|0.704", "0.723 ± 0.021|0.710", "0.715 ± 0.018|0.697", "0.776 ± 0.015|0.748", "0.528 ± 0.043|0.522", "0.841 ± 0.007|0.820", "0.887 ± 0.009|0.882", "0.765 ± 0.016|0.747"],
    "LR defaults": ["0.775 ± 0.012|0.773", "0.729 ± 0.028|0.720", "0.685 ± 0.018|0.688", "0.696 ± 0.021|0.697", "0.787 ± 0.016|0.776", "0.445 ± 0.056|0.454", "0.856 ± 0.005|0.862", "0.888 ± 0.007|0.884", "0.766 ± 0.012|0.750"],
    "Random forest (best)": ["0.773 ± 0.013|0.758", "0.731 ± 0.015|0.714", "0.727 ± 0.016|0.712", "0.726 ± 0.015|0.711", "0.789 ± 0.020|0.769", "0.539 ± 0.029|0.519", "0.852 ± 0.008|0.843", "0.889 ± 0.010|0.885", "0.758 ± 0.017|0.754"],
    "SVM (RBF)": ["0.751 ± 0.011|0.730", "0.716 ± 0.016|0.698", "0.716 ± 0.018|0.699", "0.710 ± 0.015|0.690", "0.777 ± 0.018|0.740", "0.516 ± 0.030|0.506", "0.836 ± 0.004|0.824", "0.888 ± 0.009|0.879", "0.761 ± 0.013|0.750"],
    "XGBoost": ["0.771 ± 0.014|0.751", "0.727 ± 0.017|0.707", "0.722 ± 0.019|0.707", "0.722 ± 0.017|0.704", "0.791 ± 0.028|0.752", "0.525 ± 0.036|0.511", "0.851 ± 0.007|0.847", "0.894 ± 0.011|0.887", "0.769 ± 0.018|0.749"],
}
rows = [["Model"] + [m for m, _ in M]]
for name, vals in T.items():
    rows.append([name] + [f"{v.split('|')[0]}<br/><b>{v.split('|')[1]}</b>" for v in vals])
table(rows, [2.6 * cm] + [1.55 * cm] * 9, extra=[("BACKGROUND", (0, 3), (-1, 3), colors.HexColor("#eaf6f3"))],
      caption="<b>Table 2.</b> All models × all metrics. First line of each cell: 5-fold stratified CV (mean ± SD on the training set); "
              "bold second line: held-out test set (n = 885). Selected model shaded. On the test set the best Enrolled F1 is the baseline's (0.522); "
              "per-class test recall of the forest is 0.722 (Dropout), 0.560 (Enrolled), 0.853 (Graduate).")

H2("Sub-question 1: how early can outcomes be predicted?")
P("We repeated the pipeline on three information stages (Figure 2, Table 3): enrolment only (all curricular-unit columns removed), "
  "enrolment plus first-semester results, and the full first year. <b>Neither early stage reaches the target of 0.02 below the full "
  "model.</b> Enrolment data alone gives a macro-F1 of 0.570, 0.156 below the full model (CI −0.173 to −0.138), and the model recovers "
  "fewer than four in ten Enrolled students. First-semester results close most of the gap (0.687) but stay 0.039 below (CI −0.057 to −0.021; "
  "even the optimistic end of the interval is outside the margin). The loss is not spread evenly: Dropout recall falls only from 0.750 to 0.727, "
  "whereas Enrolled recall falls from 0.567 to 0.472. For an early-warning use case this means that a semester-1 flag for likely dropouts "
  "is almost as sensitive as the end-of-year flag, while the intermediate Enrolled class is the first to become unpredictable.")
S = []
rows = [["Stage", "Columns", "RF CV macro-F1 [95% CI]", "Δ vs full [95% CI]", "Dropout recall", "Enrolled recall", "RF test F1", "LR CV F1"]]
for lab, st in [("Enrolment only", "enrolment"), ("+ Semester 1", "semester1"), ("+ Semester 2 (full year)", "full")]:
    k = f"S1|{st}|RF|L1"; m, lo, hi = ci(R[k]["folds"]["f1"])
    d = paired(R[k]["folds"]["f1"], R["S1|full|RF|L1"]["folds"]["f1"])
    rows.append([lab, R[k]["ncols"], f"{m:.3f} [{lo:.3f}, {hi:.3f}]", "reference" if st == "full" else f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]",
                 f3(np.mean(R[k]["folds"]["rec_D"])), f3(np.mean(R[k]["folds"]["rec_E"])), f3(R[k]["test"]["f1"]), f3(np.mean(R[f"S1|{st}|LR|L1"]["folds"]["f1"]))])
table(rows, [3.4 * cm, 1.3 * cm, 3.4 * cm, 3.1 * cm, 1.5 * cm, 1.5 * cm, 1.3 * cm, 1.3 * cm],
      caption="<b>Table 3.</b> Sub-question 1: information stages (random forest + L1 selection, 3×5-fold CV; paired differences on identical folds, all p &lt; 0.001).")
fig("fig/fig_stages.png", "<b>Figure 2.</b> Left: macro-F1 per stage for both model families; the dotted line is the full model minus 0.02. "
    "Right: recall of the two classes that matter most for an adviser.", width=W * 0.86)
P("<b>Sub-question 2 (encoding).</b> Target encoding reduced the width of the five high-cardinality blocks from 101 to 58 columns at no measurable cost for logistic "
  "regression (Week 2). For the tuned forest, one-hot encoding was not better: it scored 0.721 against 0.726 for target encoding "
  "(Δ = −0.005, CI −0.020 to +0.011), and XGBoost showed a non-significant lead for one-hot in Week 3 (+0.011, p = 0.29). We therefore found no detectable effect of the encoding on how many variables can be dropped, "
  "while target encoding gives a much narrower input and explanations over named columns.")

# ------------------------------------------------------------------------------------------ ABLATION
H1("6. Ablation Study")
P("Table 4 removes or replaces one component of the full pipeline at a time and compares it with the full pipeline on the same 15 folds (random "
  "forest with the tuned hyperparameters; the full pipeline is the engineered, target-encoded, L1-selected, class-weighted forest). "
  "The 'PCA' row <i>adds</i> the component that we rejected in Week 2, to show what the pipeline would lose by including it. "
  "<b>Two components matter in a statistically clear way.</b> Adding PCA at 90% variance costs 0.058 macro-F1 "
  "(CI −0.086 to −0.031) and Enrolled recall falls from 0.567 to 0.455; and the choice of model family is worth +0.013 over logistic regression "
  "(p = 0.029). <b>Class weighting is the component that shapes the error profile</b>: removing it changes macro-F1 by −0.014 (CI −0.030 to +0.002, "
  "not significant) but Enrolled recall collapses from 0.567 to 0.405 while Dropout recall rises to 0.777, i.e. the forest trades the "
  "intermediate class for the majority. The remaining components are indistinguishable from noise on this dataset: tuned versus default "
  "hyperparameters (+0.006), trajectory features (+0.006), target versus one-hot encoding (+0.005) and the whole engineering and selection "
  "step (raw 36 features with 106 columns, +0.005; no selection with 58 columns scores 0.007 <i>higher</i>, p = 0.12). Their value is "
  "simplicity rather than accuracy: the full pipeline gives the same macro-F1 with 32 instead of 106 columns, and its explanations "
  "refer to named, interpretable columns. We stress that these confidence intervals are about ±0.015, so effects below that cannot be ranked.")
rows = [["Variant (one change at a time)", "Columns", "CV macro-F1", "Δ vs full [95% CI]", "p", "Enrolled recall", "Test F1"]]
items = [("<b>Full pipeline</b>", "S1|full|RF|L1"), ("No feature selection", "S1|full|RF|noselect"),
         ("No feature engineering, no selection (raw 36 features, one-hot)", "AB|No feature engineering, no selection (raw 36, one-hot)"),
         ("One-hot instead of target encoding", "AB|One-hot instead of target encoding"), ("No trajectory features", "AB|No trajectory features"),
         ("Default instead of tuned hyperparameters", "AB|Default RF hyperparameters"), ("No class weighting", "AB|No class weighting"),
         ("+ PCA (90% variance)", "AB|+PCA 90% variance"), ("Logistic regression instead of forest", "S1|full|LR|L1")]
sig = []
for i, (lab, k) in enumerate(items, 1):
    m, lo, hi = ci(R[k]["folds"]["f1"])
    if k == "S1|full|RF|L1":
        rows.append([lab, R[k]["ncols"], f3(m), "reference", "-", f3(np.mean(R[k]["folds"]["rec_E"])), f3(R[k]["test"]["f1"])])
    else:
        d = paired(R[k]["folds"]["f1"], R["S1|full|RF|L1"]["folds"]["f1"])
        rows.append([lab, R[k]["ncols"], f3(m), f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]", f"{d[3]:.3f}", f3(np.mean(R[k]["folds"]["rec_E"])), f3(R[k]["test"]["f1"])])
        if d[3] < 0.05: sig.append(i)
table(rows, [5.6 * cm, 1.3 * cm, 1.7 * cm, 3.4 * cm, 1.1 * cm, 1.7 * cm, 1.3 * cm],
      extra=[("TEXTCOLOR", (3, r), (4, r), colors.HexColor("#b3202f")) for r in sig] + [("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#eaf6f3"))],
      caption="<b>Table 4.</b> Ablation study (random forest, 3×5-fold CV). Red: p &lt; 0.05.")
fig("fig/fig_ablation.png", "<b>Figure 3.</b> Change in macro-F1 for each ablation relative to the full pipeline (paired, corrected 95% CI).", width=W * 0.80)

# ------------------------------------------------------------------------------------------ SHAP
H1("7. Model Interpretability")
P("SHAP values [6, 12] were computed with TreeExplainer on the matrix that actually enters the forest, so the explanation covers all 32 named columns; "
  "they are exact and, for a random forest, expressed in probability points (base value about 1/3 per class because of class weighting; "
  "base value plus SHAP values reproduces the predicted probability to 10<super>-13</super>). SHAP describes how the model uses the features, "
  "not why students leave; domain reasons below are hypotheses consistent with the data.")
fig("nbfig/w3_c53_0.png", "<b>Figure 4.</b> Global SHAP summary for the Dropout class (test set; red = high feature value). "
    "Low approval rates, unpaid fees, higher age and falling grades push predicted dropout risk up.", width=W * 0.62)
P("<b>Global picture.</b> The model relies mainly on the two engineered approval rates, the second semester slightly more than the first. Students "
  "with low rates (blue) receive up to +0.35 in predicted Dropout probability and students who passed almost everything about −0.15. "
  "Tuition fees not up to date is the clearest split: arrears add +0.10 to +0.37, payment up to date gives a small negative push. Whether arrears "
  "cause the exit or follow a decision to leave cannot be told from these data, but they are a strong signal that the institution already holds. "
  "Older entrants are pushed towards dropout (hypothesis: mature students combine study with work or family, which the data do not record), and a "
  "falling grade increases risk beyond the average level. Parental background, inflation and GDP contribute little once the student's own "
  "record is known. <b>Connection to the research question:</b> the features that carry the signal are exactly the ones retained by L1 selection and "
  "the engineered trajectory features, which is why 26 of 58 columns could be removed without loss, whereas PCA spreads these few strong "
  "signals over components dominated by high-variance but weakly informative columns, loses accuracy and, in addition, would destroy the "
  "named-feature explanation that an adviser needs.")
fig("nbfig/w3_c60_0.png", "<b>Figure 5.</b> Local explanation 1 (correct): test row 4384, true Dropout, predicted Dropout with probability 0.85.", width=W * 0.62)
P("<b>Local explanation 1 (correct prediction).</b> The student is 27, passed 2 of 6 units in semester 1 and 4 of 6 in semester 2, and is not up to date with "
  "fees. The predicted dropout probability is 0.85 against a base value of 0.33. Unpaid fees contribute +0.29, the weak first semester +0.12, age about +0.06, "
  "and the improved second semester only +0.04. An adviser can check and discuss both fees and academic progress, although the explanation does not say why fees "
  "are unpaid.")
fig("nbfig/w3_c63_0.png", "<b>Figure 6.</b> Local explanation 2 (incorrect): test row 2117, true Dropout, predicted Graduate (P(Dropout) = 0.005).", width=W * 0.62)
P("<b>Local explanation 2 (incorrect prediction).</b> This 18-year-old passed all 8 units in both semesters with an average grade of 12.8, paid fees on time and "
  "studies in a course with a low dropout rate. Almost every feature pushes the Dropout probability down; the only upward push is application "
  "order = 5 (this was the fifth-choice course, +0.01). The model is confident (P(Graduate) = 0.975) and wrong; nothing in the first-year record "
  "distinguishes the student from a graduate, so no model on these features could have flagged this case.")

# ------------------------------------------------------------------------------------------ ERROR ANALYSIS
H1("8. Error Analysis")
P("To analyse errors with enough students per subgroup we pooled 4,424 out-of-sample predictions: out-of-fold predictions for the 3,539 training students "
  "(five folds) and test-set predictions for the remaining 885, each made by a model that had not seen the student. Pooled accuracy is 0.770 and "
  "macro-F1 0.723, in line with Table 2. Of the 1,421 dropouts, 1,045 (73.5%) are found, 221 are predicted as Enrolled and 155 (10.9%) as Graduate. "
  "Of the 794 Enrolled students only 57.4% are found; 26.6% are predicted as Graduate and 16.0% as Dropout. Graduates are rarely mistaken for dropouts (3.2%), "
  "so few false alarms reach advisers.")
fig("nbfig/w3_c43_0.png", "<b>Figure 7.</b> Confusion matrix of the selected random forest on the test set (counts and row-normalised).", width=W * 0.80)
fig("fig/fig_errors.png", "<b>Figure 8.</b> Error patterns (4,424 out-of-sample predictions). Left: dropout recall by subgroup; centre: error rate by confidence; right: error "
    "rate by course (courses with at least 100 students; best three and worst four).", width=W)
P("<b>Pattern 1: Enrolled is a boundary class.</b> Enrolled students predicted as Graduate passed 80–82% of their units and paid their fees, like real graduates; "
  "those predicted as Dropout passed 47% and then 33%, had falling grades and often owed fees. Of the 42 Enrolled students with overdue fees, 62% are predicted "
  "as Dropout (Enrolled recall 0.21). 'Enrolled' means still studying beyond the normal duration, and the first-year record does not separate slow students who will finish from those who will leave, "
  "consistent with the t-SNE map of Week 2, where Enrolled has no region of its own.")
P("<b>Pattern 2: missed dropouts look healthy, and are younger or on scholarship.</b> Dropout recall is 0.57 for students aged 19 or younger (409 dropouts, 81 of them predicted as Graduate) but 0.88 for students "
  "of 30 and above; it is 0.55 for scholarship holders (134 dropouts, 42 predicted as Graduate, 27% of all dropout-to-Graduate errors from 9% of the dropouts) against 0.76 for others, and 0.62 for students whose fees are "
  "up to date against 0.97 for those in arrears. Among the 155 missed dropouts 84% passed at least 80% of their first-semester units, and 93% had paid fees. "
  "The model has learned that struggling, older, indebted students leave, and therefore overlooks students who leave despite a good record. Plausible explanations are "
  "departures after the first year or transfers to a preferred programme, both recorded as dropout; neither can be tested with this data.")
P("<b>Pattern 3: some courses are systematically harder.</b> Animation and Multimedia Design (course 171, n = 215) has a 45.1% error rate against 21.9% for all other courses, and its students "
  "pass 88% of their units on average although 38% drop out, so the academic record carries little signal there. "
  "Gender differences are smaller (error 21.3% for women, 26.3% for men; dropout recall 0.71 versus 0.76).")
P("<b>Pattern 4: confidence is informative.</b> The error rate is 49.8% when the top predicted probability is at most 0.5, 27.8% between 0.6 and 0.7, and only 4.3% above 0.9. Predictions "
  "with confidence below 0.6 (29.7% of students) are wrong 46.7% of the time, while those at 0.8 or above (44.3%) are wrong 6.2% of the time. We therefore show a low-confidence "
  "warning in the app. <b>What the errors suggest:</b> recall is limited more by the information in the features than by the model, so further tuning is unlikely to help; the gains "
  "must come from new information, and the unequal recall across age and scholarship groups must be checked before any operational use.")

# ------------------------------------------------------------------------------------------ DEPLOYMENT
H1("9. Deployment")
P(f"The final model is deployed as a Streamlit application on Streamlit Community Cloud, built from our public repository ({REPO_URL}). "
  f"<b>Public URL: {APP_URL}</b> (no login required). The app loads three saved scikit-learn pipelines (joblib, 4–5 MB each; engineering, target encoding, "
  "L1 selection and random forest), so inputs pass through exactly the steps used in training; the module that defines the custom transformer is shipped with the app and the "
  "scikit-learn version is pinned in requirements.txt.")
P("<b>User interface.</b> The adviser first chooses what is known about the student: at enrolment, after semester 1, or after semester 2 (end of the first year), which selects "
  "the corresponding model (test macro-F1 0.56, 0.70 and 0.71). A form then asks only for the inputs of that stage, grouped as student (age, gender, marital status, displacement), admission (course, "
  "attendance, application mode and order, previous qualification and grade, admission grade), finances (fees up to date, scholarship, debtor) and, if available, semester results (units enrolled, "
  "approved, credited, evaluations, without evaluation, average grade). Coded fields are dropdowns with readable labels; family background and unemployment rate sit in an optional section and default to the "
  "training median or mode, because their SHAP contribution is small. Two buttons load the example students of Section 7 so that the demonstration is reproducible.")
P("<b>Output.</b> The app returns the predicted outcome (Dropout, Enrolled or Graduate) with its confidence, a bar chart of the three class probabilities, a warning when the top "
  "probability is below 0.6 (Section 8), and a short reminder that a Graduate prediction means 'no warning signs in the data' and not a guarantee. "
  "The explanation is a SHAP waterfall plot of the Dropout probability for this student, computed live with TreeExplainer, plus three plain-language sentences naming the features that moved the "
  "prediction most and in which direction. A caption states that SHAP shows what the model uses and not why students leave. Loading example A returns Dropout with 0.86 confidence, "
  "explained mainly by unpaid fees (+0.29) and the weak first semester; example B returns Graduate with 0.98, the missed case of Figure 6.")

# ------------------------------------------------------------------------------------------ DISCUSSION
H1("10. Discussion, Limitations and Future Work")
P("<b>Answer to the research question.</b> Feature reduction by supervised selection does not degrade macro-F1 until the model is cut to very few columns: the random forest keeps its score from 58 down to about 24 "
  "columns (Δ = +0.001 at 24), loses a non-significant 0.009 at 16 and a significant 0.056 at seven, so the point of degradation lies between roughly 16 and 7 columns. "
  "PCA degrades performance at every threshold tested, from −0.035 at 99% of the variance (26 components) to −0.068 at 80%. Early prediction is possible only in part: "
  "enrolment data alone are weak (0.57) and first-semester data remain 0.039 below the full year, although they retain almost all of the Dropout recall. Encoding "
  "made no detectable difference. Practically, the adviser form can be limited to the 27 raw inputs behind the 32 retained columns, five of which (family background and unemployment rate) are optional.")
P("<b>What the model cannot do.</b> It is a first-year risk score, not a diagnosis. It cannot identify the 11% of dropouts with a healthy first-year record, who are disproportionately young and "
  "on scholarship, and it recovers fewer than six in ten Enrolled students, so it should not be used to rule students out of support. Dropout recall differs strongly between age and "
  "scholarship groups, which is a fairness concern if the score were used operationally. The data come from one institution and cover several cohorts without a date, so we could not test "
  "temporal generalisation; our test set of 885 students gives a standard error of about 0.015 in macro-F1, comparable to the differences between tuned models and between most ablation steps. "
  "The 'Tuition fees up to date', 'Debtor' and 'Scholarship' variables are grouped with enrolment data in the dataset description, but their recording time is not documented; if they are updated during the "
  "year, the enrolment-stage result would be optimistic, and the true early-stage performance may be lower than 0.57. The dropout label also mixes real exits with transfers, which a model on academic and financial data cannot separate.")
P("<b>Data that would help.</b> Engagement data (attendance, learning-platform activity in the first weeks), the reason recorded for leaving, and the year of entry would address the missed healthy-record dropouts, "
  "the transfer hypothesis and temporal validation. <b>Concrete future work:</b> add early engagement features and test whether they close the 0.039 gap between the semester-1 stage and the full-year model "
  "for Dropout recall at fixed 80% precision, using the same 3×5-fold protocol and paired confidence intervals, and replace the global class weights by group-aware thresholds checked on the age and scholarship groups of Section 8.")

# ------------------------------------------------------------------------------------------ REFERENCES
story.append(Spacer(1, 4))
story.append(Paragraph("References", h1))
refs = [
    "D. Andrade-Girón <i>et al.</i>, “Predicting student dropout based on machine learning and deep learning: A systematic review,” <i>EAI Endorsed Trans. Scalable Inf. Syst.</i>, vol. 10, no. 5, 2023, doi: 10.4108/eetsis.3586.",
    "V. Realinho, J. Machado, L. Baptista, and M. V. Martins, “Predicting student dropout and academic success,” <i>Data</i>, vol. 7, no. 11, p. 146, 2022, doi: 10.3390/data7110146.",
    "A. Mincevičius, “Interpretable machine learning approaches for student dropout prediction in higher education,” <i>New Trends Comput. Sci.</i>, vol. 4, no. 1, pp. 146–160, 2026, doi: 10.3846/ntcs.2026.27184.",
    "D. Zapata-Medina, A. Espinosa-Bedoya, and J. A. Jiménez-Builes, “Improving the automatic detection of dropout risk in middle and high school students: A comparative study of feature selection techniques,” <i>Mathematics</i>, vol. 12, no. 12, Art. 1776, 2024, doi: 10.3390/math12121776.",
    "L. Breiman, “Random forests,” <i>Mach. Learn.</i>, vol. 45, no. 1, pp. 5–32, 2001.",
    "S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in <i>Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, vol. 30, 2017.",
    "C. Nadeau and Y. Bengio, “Inference for the generalization error,” <i>Mach. Learn.</i>, vol. 52, no. 3, pp. 239–281, 2003.",
    "D. Micci-Barreca, “A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems,” <i>ACM SIGKDD Explor. Newsl.</i>, vol. 3, no. 1, pp. 27–32, 2001.",
    "F. Pedregosa <i>et al.</i>, “Scikit-learn: Machine learning in Python,” <i>J. Mach. Learn. Res.</i>, vol. 12, pp. 2825–2830, 2011.",
    "T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in <i>Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min.</i>, 2016, pp. 785–794.",
    "I. Guyon, J. Weston, S. Barnhill, and V. Vapnik, “Gene selection for cancer classification using support vector machines,” <i>Mach. Learn.</i>, vol. 46, pp. 389–422, 2002.",
    "S. M. Lundberg <i>et al.</i>, “From local explanations to global understanding with explainable AI for trees,” <i>Nat. Mach. Intell.</i>, vol. 2, pp. 56–67, 2020.",
]
for i, r in enumerate(refs, 1):
    story.append(Paragraph(f"[{i}] {r}", ref))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2.1 * cm, 1.2 * cm, "Group 2 · Project 6 · MSc Machine Learning · Week 4 Technical Report")
    canvas.drawRightString(A4[0] - 2.1 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=2.1 * cm, rightMargin=2.1 * cm, topMargin=1.9 * cm, bottomMargin=1.9 * cm,
                      title="How Few Features Are Enough? Student dropout prediction", author="Group 2 - Project 6")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")], onPage=footer)])
doc.build(story)
print("built", OUT)
