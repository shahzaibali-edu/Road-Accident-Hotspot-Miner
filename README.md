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

- **1,343 DBSCAN hotspot clusters** (eps = 0.25 km, min_samples = 250,
  haversine): **972 in CA** (mean radius 0.50 km, covering 52.03% of CA
  crashes) and **371 in FL** (mean radius 0.36 km, 65.17% of FL crashes).
  The largest cluster contains **1,092 crashes**, 16.85% of them high
  severity. Looser settings (eps = 0.50–1.00 km) chain whole freeway
  corridors into mega-clusters covering 37–44% of CA crashes, which is why
  the tight setting was chosen. MiniBatch K-Means at matched k gives much
  larger, less focused zones (mean radius 2.26 km in CA, 2.87 km in FL)
  and cannot label background crashes as noise.
- Top association rule: **Junction + Summer → high severity**, lift
  **1.655** on train and **1.572** on held-out test (stable across the
  temporal split). Rules were mined on the stratified training split
  (n = 397,440; high-severity base rate 19.55%).
- Severity classification (macro-F1, pre-crash features only):

  | Model | Stratified test | 5-fold CV (train) |
  |---|---|---|
  | Dummy (prior) | 0.2216 | — |
  | Decision Tree (depth 5, balanced) | 0.2230 | 0.1928 ± 0.0163 |
  | Random Forest (100 trees, balanced) | 0.3289 | 0.3678 ± 0.0011 |
  | **LightGBM (sqrt-balanced)** | **0.4662** | **0.4585 ± 0.0050** |

- **Leakage audit:** adding post-crash `Distance(mi)` inflates LightGBM
  macro-F1 from 0.4662 to 0.5308 (+0.0646). It is excluded from the
  primary model and from the app.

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
| Mubashara Anees | Data lead | Association rules | Data acquisition, cleaning and leakage fixes, Apriori/FP-Growth rules, drift filter, min-support sensitivity, temporal validation |
| Shahzaib Ali | Mining lead | Severity classification | Sampling, EDA, baselines, Random Forest/LightGBM, cross-validation, leakage ablation |
| Abdul Ahad Khan | Product lead | Spatial clustering | DBSCAN haversine sweep, K-Means comparison, Streamlit app and deployment |

The three mining techniques were divided one per member, as required:
association rules (Mubashara), classification (Shahzaib), and spatial
clustering (Ahad).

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
