import copy
from pptx import Presentation
from pptx.util import Emu, Pt
from PIL import Image

# ====== EDIT AFTER DEPLOYING ======
APP_URL = "https://REPLACE-WITH-YOUR-APP.streamlit.app"
REPO_URL = "https://github.com/REPLACE-WITH-YOUR-REPO"
# ==================================
SRC = "/mnt/user-data/uploads/TeamNumber_Week4_Slides_TEMPLATE.pptx"
OUT = "Group2_ProjectNumber6_Week4_Slides.pptx"
W2 = "Group2_ProjectNumber6_Week2_FeatureEngineering.ipynb"
W3 = "Group2_ProjectNumber6_Week3_Modelling.ipynb"

prs = Presentation(SRC)
S = {i: s for i, s in enumerate(prs.slides, 1)}


def shapes(i, name=None, contains=None):
    out = []
    for sh in S[i].shapes:
        if name and sh.name != name:
            continue
        if contains and not (sh.has_text_frame and contains in sh.text_frame.text):
            continue
        out.append(sh)
    return out


def setp(para, *texts):
    """Set the text of a paragraph keeping the formatting of its runs (extra text goes to the last run)."""
    runs = para.runs
    if not runs:
        r = para.add_run(); runs = [r]
    for k, r in enumerate(runs):
        r.text = texts[k] if k < len(texts) else ""
    if len(texts) > len(runs):
        runs[-1].text = "".join(texts[len(runs) - 1:])


def settf(shape, paras):
    """paras: list of None (keep) or tuple/str per paragraph index."""
    ps = shape.text_frame.paragraphs
    for k, t in enumerate(paras):
        if t is None:
            continue
        setp(ps[k], *((t,) if isinstance(t, str) else t))


def first(i, contains, name=None):
    r = shapes(i, name=name, contains=contains)
    assert r, (i, contains)
    return r[0]


def cell(tbl, r, c, text):
    setp(tbl.cell(r, c).text_frame.paragraphs[0], text)


def fill_table(i, rows, start=1):
    tbl = [sh for sh in S[i].shapes if sh.has_table][0].table
    for r, row in enumerate(rows, start):
        for c, t in enumerate(row):
            cell(tbl, r, c, t)
    return tbl


def shrink(i, pt):
    tbl = [sh for sh in S[i].shapes if sh.has_table][0].table
    for row in tbl.rows:
        for c in row.cells:
            for para in c.text_frame.paragraphs:
                for r in para.runs:
                    r.font.size = Pt(pt)


def paste(i, path, pad=60000):
    """Replace the 'Paste area' placeholder by a picture scaled to fit the area."""
    area = [sh for sh in S[i].shapes if sh.name == "Paste area"][0]
    label = [sh for sh in S[i].shapes if sh.name == "Paste area label"][0]
    label._element.getparent().remove(label._element)
    w, h = Image.open(path).size
    bw, bh = area.width - 2 * pad, area.height - 2 * pad
    sc = min(bw / w, bh / h)
    pw, ph = int(w * sc), int(h * sc)
    S[i].shapes.add_picture(path, area.left + (area.width - pw) // 2, area.top + (area.height - ph) // 2, pw, ph)


def notes(i, text):
    S[i].notes_slide.notes_text_frame.text = text


# ------------------------------------------------------------------ 1 title
t = shapes(1, "Text 0")
setp(t[0].text_frame.paragraphs[0], "How few features are enough? Early prediction of student dropout")
setp(t[1].text_frame.paragraphs[0], "Group 2 · Project 6  ·  MSc Machine Learning Group Project  ·  Week 4, December 2026")
settf(first(1, "Feature Engineer"), ["Valiulla Sanzhar, 26MD0315: Feature Engineer",
                                      "Kim Sergey, 26MD0623: Modelling and Deployment Lead",
                                      "Saparkhan Laura, 26MD0344: Report Lead"])
tb = first(1, "Feature Engineer").text_frame
# the template has four role lines; we are three people, so drop the fourth paragraph
p4 = tb.paragraphs[3]._p; p4.getparent().remove(p4)
setp(first(1, "[Dataset name]").text_frame.paragraphs[0], "Predict Students' Dropout and Academic Success (Realinho et al., 2022) from the UCI repository")
setp(first(1, "[https://your-app-url]").text_frame.paragraphs[0], APP_URL)
setp(first(1, "[https://github.com/your-repo]").text_frame.paragraphs[0], REPO_URL)

# ------------------------------------------------------------------ 2 who presents
fill_table(2, [["1. Research question and why it matters", "3", "1 min", "Saparkhan Laura"],
               ["2. Our data and one feature engineering insight", "4 to 5", "1.5 min", "Valiulla Sanzhar"],
               ["3. Model comparison, ablation and SHAP", "6 to 8", "2 min", "Kim Sergey (6–7), Valiulla Sanzhar (8)"],
               ["4. Live demo of our app", "9", "2 min", "Kim Sergey"],
               ["5. Where the model fails, limitations, next steps", "10 to 11", "1 min", "Saparkhan Laura"]], start=1)

# ------------------------------------------------------------------ 3 question
settf(first(3, "Main question:"), [("Main question:  ",
      "Does reducing the number of features, by selection or PCA, lower macro-F1 for predicting student dropout, and at what point does it start to fall?")])
settf(first(3, "Why it matters"), [None, "Advisers hear about dropouts late, and every extra input they must collect delays the warning. Fewer, earlier inputs let a university act before the student leaves."])
settf(first(3, "Sub-questions"), [None, "1. Can enrolment data, alone or with semester 1, come within 0.02 macro-F1 of the full model?",
                                  "2. Does one-hot versus target encoding change how many variables we can drop?"])
settf(first(3, "Changed since proposal?"), [None, "The question is unchanged. Week 2 showed that VIF filtering and PCA hurt, so we select with L1. Week 4 adds 3×5-fold repeated CV to narrow the confidence intervals."])
notes(3, "LAURA (1 min). Say the question out loud first: does cutting features hurt, and where does it start to hurt? Why it matters: a student at risk is noticed late; every form field costs an adviser time. "
         "Sub-question 1: how early can we predict. Sub-question 2: does encoding matter. Mention nothing about model results yet.")

# ------------------------------------------------------------------ 4 data in numbers
setp(first(4, "[ ___ ]", "Text 4").text_frame.paragraphs[0], "4,424")
setp(first(4, "[ ___ ]", "Text 7").text_frame.paragraphs[0], "36")
setp(first(4, "[ __% / __% ]").text_frame.paragraphs[0], "50/32/18 %")
setp(first(4, "[ __% ]").text_frame.paragraphs[0], "0 %")
settf(first(4, "Target we predict"), [("Target we predict: ", "Target (Graduate / Dropout / Enrolled), 3-class classification"),
                                       ("Train / test split: ", "80% / 20%, stratified: yes, random_state = 42"),
                                       ("The hard part of this dataset: ", "Enrolled (18%) overlaps both other classes; five integer-coded categoricals with 17 to 46 levels; semester pairs correlate up to r = 0.95")])
settf(first(4, "Source:", "Source line"), [("Source: ", f"notebook {W2}, cell 4 (output of df.shape and value_counts())")])
notes(4, "SANZHAR (part of 1.5 min). 4,424 students, 36 features, no missing values. Classes 50/32/18. Because a majority guess gets 50% accuracy but only 0.22 macro-F1 we use macro-F1. "
         "Hard part: Enrolled is the small, fuzzy class, and the categorical codes are numbers without order.")

# ------------------------------------------------------------------ 5 FE insight
paste(5, "fig/fig_traj.png")
settf(first(5, "What we did"), [None, "Replaced the approved-units and grade pairs by approval rate (approved ÷ enrolled), grade change and a no-units flag."])
settf(first(5, "Why we did it"), [None, "Graduates pass ~90% of units; dropouts 38%, then 29%, and their grades fall 1.4 points. Raw counts hide this."])
settf(first(5, "Effect on baseline CV score"), [None, "Before: 0.7114   After: 0.7107 (macro-F1, LR). Same score; max VIF 10.6 → 7.7; now the top-2 SHAP features."])
settf(first(5, "Source:", "Source line"), [("Source: ", f"notebook {W2}, cells 38–39 (FE2)")])
notes(5, "SANZHAR. Left: raw count of approved units overlaps across classes; right: approval rate separates dropouts (near 0) from graduates (near 1). "
         "Be honest: the linear baseline score did not change, but the correlated pair is gone (VIF 10.6 to 7.7) and the model uses these features most (SHAP, slide 8).")

# ------------------------------------------------------------------ 6 model comparison
_t6 = fill_table(6, [["Logistic Regression (baseline)", "none (class weights)", "0.715 ± 0.018", "0.697", "0.882", "0.747", "0.583"],
               ["SVM (RBF)", "Grid (12/12)", "0.710 ± 0.015", "0.690", "0.879", "0.750", "0.576"],
               ["XGBoost", "Random (40/675)", "0.722 ± 0.017", "0.704", "0.887", "0.749", "0.594*"],
               ["Random Forest (best)", "Random (20/54)", "0.726 ± 0.015", "0.711", "0.885", "0.754", "0.609"]])
shrink(6, 8)
settf(first(6, "In plain words"), [("In plain words: ", "our best model, Random Forest, improves macro-F1 from 0.715 to 0.726 in CV (0.697 to 0.711 on test): a small but real gain (+0.013, p = 0.03 with repeated CV). It finds 72% of dropouts (precision 0.82).")])
settf(first(6, "Source:", "Source line"), [("Source: ", f"notebook {W3}, cells 33 and 35; repeated-CV gain from Week 4 script. CV = macro-F1, 5 folds; Test F1, ROC-AUC, PR-AUC, MCC on the test set. "
                                           "*MCC by refit (XGBoost refit F1 0.698)")])
notes(6, "KIM. Four models, all inside the same pipeline, same folds. Random forest is best by CV (0.726) and on test (0.711), but the gain over the logistic baseline is small: +0.013 with 15 folds, p = 0.03. "
         "XGBoost and SVM did not beat it. Accuracy would have picked the unweighted LR, which ignores Enrolled.")

# ------------------------------------------------------------------ 7 ablation
tbl = fill_table(7, [["Full pipeline (best model)", "0.726", "reference"],
                     ["Without feature selection", "0.732", "+0.007 (n.s.)"],
                     ["Without our engineered (trajectory) features", "0.720", "−0.006 (n.s.)"],
                     ["Default hyperparameters (no tuning)", "0.720", "−0.006 (n.s.)"],
                     ["Add PCA (90% variance)", "0.667", "−0.058 (p < 0.001)"]])
cell(tbl, 0, 1, "CV macro-F1")
settf(first(7, "The part that helped most"), [None, "The part that helped most: class weighting (Enrolled recall 0.41 → 0.57) and the forest over LR (+0.013)", None,
                                               "The part that helped least: feature selection (+0.007 without it, within noise); it only simplifies, 106 → 32 columns", None,
                                               "In plain words: PCA is the only step that clearly hurts; the other parts cannot be told apart from noise (CI about ±0.015)."])
settf(first(7, "Source:", "Source line"), [("Source: ", "Week 4 script week4_experiments.py, report Table 4 (3×5-fold CV, random forest)")])
notes(7, "KIM. One change at a time, same 15 folds. The only clear damage comes from adding PCA: minus 0.058. Class weighting does not move macro-F1 much but Enrolled recall falls from 0.57 to 0.41 without it. "
         "Selection and engineering are neutral for accuracy; their value is fewer inputs: 106 to 32 columns. Intervals are about plus or minus 0.015, so we do not rank the small effects.")

# ------------------------------------------------------------------ 8 SHAP
paste(8, "nbfig/w3_c53_0.png")
settf(first(8, "Top 3 features"), [None,
      "Approval rate (2nd, 1st sem.): when low, dropout probability rises (up to +0.35); the student is already failing units.",
      "Tuition fees up to date: when 'no', risk rises +0.10 to +0.37; an early money signal (cause or effect unknown).",
      "Age at enrollment: when high, risk rises; maybe work plus study (hypothesis).",
      ("Link to our question: ", "yes: the strong features survive selection (26 of 58 columns dropped); PCA mixes them and loses 0.04 to 0.07.")])
settf(first(8, "Source:", "Source line"), [("Source: ", f"notebook {W3}, cell 53 (SHAP beeswarm, Dropout class, test set)")])
notes(8, "SANZHAR. Read the plot: each dot is a student; right means higher dropout probability. Red is a high feature value. Low approval rates push right, unpaid fees push right a lot, older age pushes right. "
         "SHAP explains the model, not the causes. Tie back: these features are the ones selection kept.")

# ------------------------------------------------------------------ 9 demo
settf(first(9, "Open:"), [("Open:  ", f"{APP_URL}   (Streamlit Community Cloud)")])
settf(first(9, "Input we will enter"), [None, "Stage 'After semester 2'; load 'Example A' = test row 4384: age 27, Social Service, fees NOT up to date, passed 2 of 6 then 4 of 6 units"])
settf(first(9, "Prediction we expect"), [None, "Dropout (about 0.86), true answer: Dropout. Then switch to Example B (true Dropout, predicted Graduate 0.98) as the failure case."])
settf(first(9, "What the SHAP waterfall will show"), [None, "Fees not up to date (+0.29) and the weak first-semester approval rate (+0.13) push the risk up."])
settf(first(9, "Backup if the app fails"), [None, "[TODO: screen recording + HTML/PDF export saved at ________; test it separately]"])
notes(9, "KIM (2 min). Open the URL from a browser tab prepared in advance. Choose 'After semester 2', Load Example A, press Predict. Say: the model says Dropout with 86%; the waterfall shows unpaid fees and a weak first semester drive it; "
         "an adviser would talk to this student about money and study load. Then Example B: perfect grades, fees paid, model says Graduate 98% but the student dropped out; that is the limit of first-year data. "
         "Optionally show the stage selector: at enrolment the model is weak (0.56), so the app warns.")

# ------------------------------------------------------------------ 10 errors
paste(10, "fig/cm_right.png")
settf(first(10, "Pattern in the errors"), [None, "Most errors involve Enrolled (recall 56%) and dropouts with a healthy record. Row 2117: true Dropout, predicted Graduate (0.97), 8/8 units passed, fees paid, age 18. "
                                           "Dropout recall: 0.57 at age ≤19, 0.88 at 30+; 0.55 for scholarship holders."])
settf(first(10, "One specific limitation"), [None, "11% of dropouts look like graduates in first-year data, so no tuning can find them. Next: add early engagement data (attendance, platform use) and test if it closes the 0.039 gap of semester 1."])
settf(first(10, "Source:", "Source line"), [("Source: ", f"notebook {W3}, cells 43–45 and 63; subgroup rates from Week 4 error analysis (report Section 8)")])
notes(10, "LAURA. Confusion matrix of the random forest on the test set. Enrolled is confused with both others. The costliest error is a missed dropout; these look healthy in first-year data. "
          "Younger students and scholarship holders are missed more often: a fairness check is needed before real use. Confidence is informative: below 0.6 the model is wrong about 47% of the time, so the app says so.")

# ------------------------------------------------------------------ 11 answer
settf(first(11, "Our question:"), [("Our question:  ", "Does cutting features lower macro-F1, and where does it start?"),
                                    ("Our answer:  ", "Partly. Selection is free down to about 24 columns (−0.00) and costs 0.056 only near 7; PCA always hurts (−0.035 to −0.068). Early prediction: no, semester 1 is 0.039 below the full year.")])
settf(first(11, "Live app"), [None, APP_URL])
settf(first(11, "Code and notebooks"), [None, REPO_URL])
notes(11, "LAURA. Repeat the question and the answer: partly. One number: random forest keeps 0.727 macro-F1 with 24 columns instead of 58; PCA never does. "
          "Early prediction: semester 1 stays 0.039 below the full year. Then open for questions: any member may answer.")

# ================================================================== EVIDENCE SLIDES
# ------------------------------------------------------------------ E1 pipeline
setp(first(13, "[class, strategy]").text_frame.paragraphs[0], "SimpleImputer: median (numeric), most frequent (binary, codes)")
setp(first(13, "[ColumnTransformer").text_frame.paragraphs[0], "ColumnTransformer: StandardScaler (numeric), one-hot (4 codes), target encoder (5 codes)")
setp(first(13, "[method, k or threshold]").text_frame.paragraphs[0], "SelectFromModel: L1 logistic, C = 0.05, 58 → 32 columns")
setp(first(13, "[best model").text_frame.paragraphs[0], "RandomForest: 200 trees, max_features = 0.3, balanced")
lab = [sh for sh in S[13].shapes if sh.name == "Paste area label"][0]
setp(lab.text_frame.paragraphs[0],
     "features = StudentFeatureBuilder(drop_cols=NZV, combine_semesters=True, trajectory='replace')  →  ColumnTransformer(num | bin | lowcard | highcard)  →  "
     "select = SelectFromModel(L1 logistic, C=0.05)  →  model = RandomForestClassifier(class_weight='balanced')   "
     "[REPLACE WITH A SCREENSHOT of the Week 3 notebook cell 6 (week2_pipeline) and the pipeline diagram output, cell number visible]")
setp(first(13, "Source:", "Source line").text_frame.paragraphs[0], "Source: ", f"notebook {W3}, cell 6. Final number of features the model sees: 32 (original: 36)")

# ------------------------------------------------------------------ E2 FE decisions
fill_table(14, [["Special needs, Nacionality, International", "97–99% one value; International = Nacionality copy", "dropped", "no signal (31.7% vs 32.1% dropout)", "0.7111 → 0.7121"],
                ["Credited / enrolled units (1st & 2nd sem.)", "|r| = 0.94–0.95; VIF up to 22.8", "combined: total / mean", "the split is administrative; max VIF 10.6", "0.7121 → 0.7114"],
                ["1st / 2nd sem. approval rate", "approved pair r = 0.91; dropouts pass 38% → 29%", "created: approved ÷ enrolled", "size-independent; replaces raw pair", "0.7114 → 0.7107"],
                ["Grade change, no-units flag", "dropouts' grades fall 1.4 points", "created: grade2 − grade1", "keeps the trend; same step as above", "(in step above)"],
                ["Course, parents' qual. and occupation", "17 to 46 categories; 101 one-hot cols", "cross-fitted target encoding", "3 columns per variable; no false order", "0.7107 → 0.7089 (101 → 58 cols)"],
                ["Numeric columns (19)", "different scales; 4 skewed counts", "median impute + StandardScaler", "log1p tested: 0.7114 → 0.7093, rejected", "unchanged"]])
shrink(14, 7)
setp(first(14, "Source:", "Source line").text_frame.paragraphs[0], "Source: Feature Engineering notebook (Week 2), cells 20, 29, 35, 38, 41; CV = macro-F1 of LR, 15 folds")

# ------------------------------------------------------------------ E3 selection
tbl = fill_table(15, [["All features (no selection)", "58", "none", "0.709 (LR) / 0.732 (RF)"],
                      ["A: L1 logistic regression (C = 0.05)", "32", "26: rare dummies, Inflation, GDP, Mean grade, Displaced, ...", "0.713 (LR) / 0.726 (RF)"],
                      ["B: RFECV with random forest", "56 (44 median per fold)", "2: rare marital status, Application mode 42", "0.707 (LR)"]])
cell(tbl, 0, 3, "CV macro-F1")
shrink(15, 7.5)
settf(first(15, "Our final choice"), [None, "L1 with C = 0.05, 32 columns. The RFECV curve is flat from about 16 to 58 features, so its optimum (30 to 58 per fold) is arbitrary. L1 scores as well with half the columns and gives the app fewer inputs. "
                                      "For the forest, 24 columns lose nothing and 7 lose 0.056."])
setp(first(15, "Source:", "Source line").text_frame.paragraphs[0], "Source: ", f"notebook {W2}, cells 49–58; forest values from Week 4 script")

# ------------------------------------------------------------------ E4 tuning
fill_table(16, [["Random Forest", "Random, 20 of 54", "n_est. 200/500; depth None/10/20; leaf 1/2/4; max_feat. sqrt/0.3/0.5", "200, None, 1, 0.3", "0.722", "0.726", "622 s"],
                ["SVM (RBF)", "Grid, 12 of 12", "C 0.1, 1, 10, 100; gamma scale, 0.01, 0.1", "C = 10, gamma = 0.01", "0.703", "0.710", "404 s"],
                ["XGBoost", "Random, 40 of 675", "depth 3–8; lr 0.03–0.1; subsample 0.7–1; colsample 0.6–1; mcw 1–10", "depth 8, lr 0.03, sub 0.7, col 0.6, mcw 3; 185 trees", "0.707", "0.729 (0.722 nested)", "870 s"]])
shrink(16, 7)
settf(first(16, "Cross-validation used"), [("Cross-validation used: ", "StratifiedKFold(n_splits = 5, shuffle = True, random_state = 42), scoring = 'f1_macro'"),
                                            ("Why this scoring metric: ", "Enrolled is only 18%; macro-F1 weights it like the big classes, accuracy would reward ignoring it")])
setp(first(16, "Source:", "Source line").text_frame.paragraphs[0], "Source: ", "Modelling notebook (Week 3), cells 15–31")

# ------------------------------------------------------------------ E5 failed
fill_table(17, [["VIF filter (threshold 5) to remove collinear features", "dropped both 'approved' columns: CV F1 0.7114 → 0.6777 (−0.034, p = 0.001)", "re-expressed the pair as approval rates instead of deleting columns"],
                ["PCA after selection (90% variance, 16 components)", "LR 0.713 → 0.669 (−0.043); forest 0.726 → 0.667 (−0.058)", "no PCA: selection shrinks the input without loss and SHAP needs named features"],
                ["log1p transform of 4 skewed counts", "CV F1 0.7114 → 0.7093 (−0.002); extreme values (old entrants) are informative", "kept the original scale"]])
setp(first(17, "Source:", "Source line").text_frame.paragraphs[0], "Source notebook cells: ", f"{W2} cells 30, 35, 62; forest PCA from Week 4 script")

# ------------------------------------------------------------------ E6 who did what (3 members: delete the 4th row)
tbl_shape = [sh for sh in S[18].shapes if sh.has_table][0]
tbl = tbl_shape.table
tr = tbl._tbl.tr_lst[4]; tbl._tbl.remove(tr)
fill_table(18, [["Valiulla Sanzhar", "Feature Engineer", "Variance and correlation analysis, trajectory features, target encoding, L1 / RFECV / PCA, final Week 2 pipeline", f"{W2}", "slides 4, 5, 8"],
                ["Kim Sergey", "Modelling and Deployment Lead", "Four tuned models, early stopping, SHAP, Streamlit app, repository", f"{W3}; app/ folder", "slides 6, 7, 9"],
                ["Saparkhan Laura", "Report Lead", "Proposal, technical report, error analysis text, slide storyline", "report PDF; Week 1 proposal", "slides 3, 10, 11"]])
setp(first(18, "Source:", "Source line").text_frame.paragraphs[0], "Source: GitHub contributors page: ", f"{REPO_URL}/graphs/contributors   [CHECK that roles match the commits]")

# ------------------------------------------------------------------ E7 AI use
fill_table(19, [["Claude (Anthropic)", "Build the Week 4 report, slides and Streamlit app from our Week 1–3 notebooks; run the early-stage and ablation experiments",
                 "experiment script, report and slide drafts, app code", "re-ran our pipeline: LR test F1 0.6966 and RF 0.7105 match our notebooks; checked every table number; tested the app on both example students"],
                ["[other tool, if any]", "[ ]", "[ ]", "[ ]"]])
_t = [sh for sh in S[19].shapes if sh.has_table][0].table
_t._tbl.remove(_t._tbl.tr_lst[3])
setp(first(19, "We confirm").text_frame.paragraphs[0],
     "We confirm that we used an AI tool (Claude) to help write code, report and slides from our own Week 1–3 results, that we checked its numbers against our notebooks, and that every member can explain every line of our code and every sentence on these slides.  "
     "Signed: Valiulla Sanzhar, Kim Sergey, Saparkhan Laura")

# ------------------------------------------------------------------ E8 traceability
fill_table(20, [["4", "Dataset numbers", "Week 2 notebook", "4", "2 s"],
                ["5", "Feature engineering plot and score", "Week 2 notebook", "38–39", "20 s"],
                ["6", "Model comparison table", "Week 3 notebook", "33, 35 (stored results)", "about 35 min"],
                ["7", "Ablation table", "week4_experiments.py", "ablation block", "about 8 min"],
                ["8", "SHAP summary plot", "Week 3 notebook", "53", "30 s"],
                ["10", "Confusion matrix / residuals", "Week 3 notebook", "43", "5 s"]])
settf(first(20, "To reproduce"), [None, f"Repository: {REPO_URL}", None, "random_state: 42", None, "Python 3.12, scikit-learn 1.9, xgboost 3.4.1, shap 0.54.1"])

# ------------------------------------------------------------------ E9 references
refs = ["[1]  D. Andrade-Girón et al., 2023. Predicting student dropout based on ML and DL: a systematic review. EAI Trans. Scalable Inf. Syst. 10(5). doi:10.4108/eetsis.3586",
        "[2]  V. Realinho, J. Machado, L. Baptista, M. V. Martins, 2022. Predicting student dropout and academic success. Data 7(11):146. doi:10.3390/data7110146",
        "[3]  A. Mincevičius, 2026. Interpretable ML approaches for student dropout prediction in higher education. New Trends Comput. Sci. 4(1). doi:10.3846/ntcs.2026.27184",
        "[4]  D. Zapata-Medina et al., 2024. Improving the automatic detection of dropout risk: feature selection techniques. Mathematics 12(12):1776. doi:10.3390/math12121776",
        "[5]  L. Breiman, 2001. Random forests. Machine Learning 45(1):5–32.",
        "[6]  S. M. Lundberg, S.-I. Lee, 2017. A unified approach to interpreting model predictions. NeurIPS 30.",
        "[7]  C. Nadeau, Y. Bengio, 2003. Inference for the generalization error. Machine Learning 52(3):239–281."]
box = first(21, "[1]")
ps = box.text_frame.paragraphs
for k, r in enumerate(refs):
    if k < len(ps):
        setp(ps[k], r)
    else:
        newp = copy.deepcopy(ps[-1]._p); ps[-1]._p.addnext(newp)
        setp(box.text_frame.paragraphs[-1], r)
        ps = box.text_frame.paragraphs
for para in box.text_frame.paragraphs:
    for r in para.runs:
        r.font.size = Pt(8.5)

for lay in list(prs.slide_layouts) + [prs.slide_master]:
    for sh in lay.shapes:
        if sh.has_text_frame and "[number]" in sh.text_frame.text:
            for para in sh.text_frame.paragraphs:
                for r in para.runs:
                    r.text = r.text.replace("Team [number]", "Group 2 · Project 6")
for sl in prs.slides:
    for sh in sl.shapes:
        if sh.has_text_frame and "Team [number]" in sh.text_frame.text:
            for para in sh.text_frame.paragraphs:
                for r in para.runs:
                    r.text = r.text.replace("Team [number]", "Group 2 · Project 6")
prs.save(OUT)
print("saved", OUT)
