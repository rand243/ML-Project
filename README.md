# Group 2 · Project 6 — How few features are enough? (student dropout, Portalegre dataset)

MSc Machine Learning group project. Valiulla Sanzhar (Feature Engineer), Kim Sergey (Modelling and Deployment Lead), Saparkhan Laura (Report Lead).

* `notebooks/` — Week 2 (feature engineering) and Week 3 (modelling, SHAP) notebooks. They need `data.csv` (UCI id 697, `;` separated) next to them.
* `experiments/` — Week 4 code: `features.py` (pipeline components), `week4_experiments.py` (stages, ablation, sweeps), `figs.py`, report/slide builders.
* `app/` — Streamlit app (`app.py`), saved pipelines in `app/models/`, `requirements.txt`.

## Run the app locally
```
cd app
pip install -r requirements.txt
streamlit run app.py
```
## Deploy (Streamlit Community Cloud)
Push this repo to GitHub → share.streamlit.io → New app → main file path `app/app.py` → Deploy. No login is needed to open the app.
Python 3.12; scikit-learn is pinned to 1.9.1 because the saved joblib pipelines must be loaded with the same version they were trained with.
