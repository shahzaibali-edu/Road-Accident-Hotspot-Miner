# 🚦 Road-Accident Hotspot Miner

**DS-311 Data Mining · Project 13 · BS-AI 2024F, Section A · NUST**
Instructor: Dr. Zirak Khan · Lab: Syed Daniyal Asghar

**Live app:** https://road-accident-hotspot-miner.streamlit.app

Where do serious road accidents cluster, and which conditions — weather, light,
road features — are associated with severity? This project mines the US
Accidents dataset end to end: spatial hotspot clustering, association rules for
high-severity conditions, and a pre-crash severity predictor, served as an
interactive Streamlit dashboard.

## Questions we answer

1. **Where** do severe accidents cluster geographically? (DBSCAN hotspots, CA & FL)
2. **Which conditions** are associated with high severity (Severity 3–4)? (association rules, ranked by lift)
3. **Can severity be predicted before the crash**, using only pre-crash conditions? (classification with leakage-safe evaluation)

## Dataset

- **US Accidents (2016–2023)** by Moosavi et al., via Kaggle:
  https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents
- ~7.7M records across 49 US states: severity (1–4), time, coordinates,
  weather, and road-feature flags.
- License: **CC BY-NC-SA 4.0** (academic use). The raw dataset is **not**
  redistributed in this repository.
- We work on a **500,000-row stratified sample** (stratified by severity,
  `random_state=42`) so the full pipeline runs top-to-bottom on free
  Google Colab CPU. Hotspot mining focuses on California and Florida.

## Pipeline

1. **Acquire & integrate** — selected columns loaded in chunks, stratified
   sampling to 500k rows, data dictionary built programmatically.
2. **Data quality** — missing values, exact/spatiotemporal duplicates,
   inconsistent weather/wind strings, physically impossible sensor readings
   counted and handled; every decision justified in the notebook.
3. **Explore** — distributions, accident patterns by hour/weekday/season/
   weather, correlations, chi-square and Welch/Mann-Whitney hypothesis tests.
4. **Transform & reduce** — discretization of weather/time, encoding and
   scaling inside scikit-learn Pipelines (fitted on training folds only),
   exploratory PCA.
5. **Mine** — three techniques, each against a baseline:
   - **Spatial clustering:** DBSCAN with haversine distance vs. K-Means,
     with an eps / min_samples sensitivity sweep.
   - **Association rules:** Apriori rules for high severity, ranked by lift,
     with min-support sensitivity and temporal (pre-2022 vs. 2022–23) validation.
   - **Severity classification:** Dummy and Decision Tree baselines,
     Random Forest, and LightGBM, evaluated with macro-F1 (class imbalance
     makes accuracy misleading).
6. **Evaluate** — stratified 80/20 split, 5-fold stratified cross-validation,
   a temporal split, and an explicit **leakage audit**: post-crash
   `Distance(mi)` is excluded from the primary model, with an ablation
   showing its effect.
7. **Interpret** — named hotspot clusters, plain-English rules, error
   analysis, honest limitations (below).
8. **Serve** — Streamlit app with hotspot map, live severity predictor, and
   rule explorer.

## Key results

- **1,343 DBSCAN hotspot clusters** found in CA & FL; the largest cluster
  contains **1,092 crashes**, of which **16.85%** were high severity.
- Top association rule: **Junction + Summer → high severity**, lift
  **1.655** on train and **1.572** on held-out test (stable across the
  temporal split). Rules were mined on the stratified training split
  (n = 397,440; high-severity base rate 19.55%).
- Best severity model: **LightGBM, macro-F1 = 0.4662** on the stratified
  test split, using pre-crash features only.
- <!-- TODO(team): add DBSCAN eps/min_samples, K-Means comparison number,
       and Random Forest macro-F1 from the notebook before submission. -->

## Web app

Three tabs, matching the three questions:

- **📍 Hotspot Map (DBSCAN)** — interactive map and ranked table of the top
  spatial blackspot clusters in CA & FL.
- **⚡ Live Severity Predictor** — change hour, weather, light, and road
  features; the LightGBM model returns predicted severity with class
  probabilities. Includes preset scenarios (LA surface street, FL interstate
  night rain, junction at dusk).
- **📋 High-Risk Rules (Apriori)** — top high-severity rules with train/test
  and temporal lift, including drift status.

## How to run

### Web app (local)

```bash
git clone https://github.com/shahzaibali-edu/Road-Accident-Hotspot-Miner.git
cd Road-Accident-Hotspot-Miner
pip install -r requirements.txt
streamlit run app.py
```

The app loads `Data/hotspots_ca_fl_dbscan.parquet` and
`Models/lgbm_severity_bundle.joblib`, both included in this repo.

### Notebook (Google Colab)

1. Download the dataset from the Kaggle link above.
2. Upload `US_Accidents_March23.csv` to your Google Drive under
   `MyDrive/Data_Mining_Project/Data/`.
3. Open `P13_Hotspot_Miner.ipynb` in Colab and **Run all**.
   The first cells mount Drive, build the 500k stratified sample, and cache
   it as parquet; later cells reuse the cache.

Notebook-only dependencies (pre-installed on Colab except mlxtend):
`mlxtend`, `matplotlib`, `seaborn`, `scipy`.

## Repository structure

```
├── P13_Hotspot_Miner.ipynb          # full pipeline, stage by stage
├── app.py                           # Streamlit dashboard (3 tabs)
├── requirements.txt                 # app dependencies
├── Data/
│   └── hotspots_ca_fl_dbscan.parquet
├── Models/
│   └── lgbm_severity_bundle.joblib
└── project_progress_methodology_log.md
```

## Team & contributions

| Member | Lead role | Mining technique implemented | Main contributions |
|---|---|---|---|
| Shahzaib Ali | <!-- confirm --> | Severity classification | Sampling, EDA, baselines, Random Forest/LightGBM, CV + leakage ablation, Streamlit app |
| Mubashara Anees | <!-- confirm --> | Association rules | Data cleaning/leakage fixes, Apriori rules, drift filter, min-support sensitivity, temporal validation |
| Abdul Ahad Khan | <!-- confirm --> | Spatial clustering | DBSCAN haversine sweep, K-Means comparison, app refactor (paths, caching, UI) |

<!-- TODO(team): confirm lead roles (Data / Mining / Product) per member. -->

## Limitations

- US data only. Comparable open, geocoded accident data for Pakistan is
  largely missing, so hotspot locations do not transfer directly; the
  method does.
- Severity is imbalanced and partly a reporting artifact (which agency
  recorded the crash), which caps achievable macro-F1.
- Association rules show association, not causation.
- The predictor uses pre-crash conditions only and is a risk indicator,
  not a safety guarantee.

## AI-use disclosure

Generative AI tools were used for code assistance, debugging, and
documentation drafting, as allowed by the course policy. All analysis
decisions, results, and interpretations were verified by the team, and
every member can explain the pipeline in the viva.
