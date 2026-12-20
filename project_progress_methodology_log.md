# Methodology & Progress Log: P13 — Road-Accident Hotspot Miner (Final)

**Course:** DS-311 Data Mining (Fall 2026)
**Project Title:** P13 · Road-Accident Hotspot Miner
**Core Research Question:** *Where do serious road accidents cluster, and which conditions (weather, light, road features) are associated with severity?*
**Dataset:** US Accidents (2016–2023) by Moosavi et al. (Kaggle, CC BY-NC-SA 4.0)
**Live App:** https://road-accident-hotspot-miner.streamlit.app
**Team:** Mubashara Anees (Data lead, association rules) · Shahzaib Ali (Mining lead, severity classification) · Abdul Ahad Khan (Product lead, spatial clustering)

---

## 1. Executive Summary (M0 – M4, Final)

| Milestone | Status | Key Deliverables Completed |
| :--- | :--- | :--- |
| **M0: Proposal & Setup** | Completed | 1-page proposal, GitHub repository initialized, memory-safe data loader built in Google Colab, deliberate stratified sampling ($N = 500,000$). |
| **M1: Data Quality & EDA** | Completed | Programmatic data dictionary, deduplication, sensor validity checks, leakage-safe train/test split ($80/20$), imputation, outlier handling, discretization, visual EDA, and statistical hypothesis testing ($\chi^2$, Welch's $t$-test, Mann-Whitney $U$). |
| **M2: Transformations & First Models** | Completed | `ColumnTransformer` preprocessing pipeline, PCA dimensionality reduction evaluation, baseline multi-class classifiers (`DummyClassifier` vs. balanced `DecisionTreeClassifier`), and baseline association rules (`Conditions` $\rightarrow$ `High_Severity`). |
| **M3: Core Complete & Clustering** | Completed | Haversine DBSCAN hotspot mining in CA & FL vs. MiniBatch $K$-Means, Random Forest severity model, association rules refinement, Streamlit app with hotspot map. |
| **M4: Evaluation & Deployment** | Completed | 5-fold stratified cross-validation, LightGBM final model, explicit `Distance(mi)` leakage ablation, association-rule drift/sensitivity and temporal validation, public Streamlit deployment. |

---

## 2. Detailed Methodology & Pipeline Architecture

### Stage 1: Data Acquisition & Deliberate Sampling (M0/M1)
* **Selective Feature Loading:** Instead of loading all 46 raw columns into memory, we selected 39 domain-relevant columns (Target, Temporal/Spatial, Weather, Binary Road Flags, Light Conditions, and `Description`) to stay well below Google Colab's $12\text{ GB}$ RAM ceiling.
* **Stratified Sampling:** The raw dataset contains $7,728,394$ rows. Following course guidelines, we performed stratified random sampling (`random_state = 42`) on the target variable `Severity` to extract exactly $500,000$ rows.
* **Distribution Preservation:** Both the raw dataset and our $500,000$-row sample exhibit the same class proportions:
  * **Severity 1:** $0.87\%$
  * **Severity 2:** $79.67\%$
  * **Severity 3:** $16.81\%$
  * **Severity 4:** $2.65\%$

### Stage 2: Data-Quality Report & Leakage-Safe Preprocessing (M1)
1. **Dropping Target Leakage & Constant Columns:**
   * Dropped `End_Time`, `End_Lat`, and `End_Lng` immediately because they are recorded *after* an accident clears and directly leak accident duration/severity.
   * Dropped `Country` (constant `"US"`) and `Turning_Loop` (constant `False`, zero variance).
   * Dropped `Wind_Chill(F)` due to high missingness ($25.82\%$) and strong collinearity with `Temperature(F)` and `Wind_Speed(mph)`.
2. **Uniqueness & Deduplication:**
   * Checked exact `ID` duplicates ($0$ found).
   * Checked composite event keys (`Start_Time`, `Start_Lat`, `Start_Lng`, `Severity`) and discovered **$2,886$ repeated event duplicates** caused by multiple traffic sensors logging the same crash. Removing these left **$497,114$ unique accident records**.
3. **Consistency & String Harmonization:**
   * Standardized 24 noisy `Wind_Direction` strings (e.g., `"Calm"` $\rightarrow$ `"CALM"`, `"North"` $\rightarrow$ `"N"`, `"NNW"` $\rightarrow$ `"NW"`).
   * Consolidated 106 granular `Weather_Condition` strings into 7 clean, domain-meaningful categories (`Clear`, `Cloudy`, `Rain`, `Fog_Low_Vis`, `Snow_Ice`, `Thunderstorm`, `Windy_Dust`).
4. **Physical Validity Checks:**
   * Enforced physical sensor bounds (e.g., Temperature within $[-60^\circ\text{F}, 140^\circ\text{F}]$, Humidity within $[0\%, 100\%]$, Pressure within $[15\text{ in}, 45\text{ in}]$).
   * Flagged and replaced $3$ impossible `Temperature(F)` readings and $3$ invalid `Pressure(in)` readings with `NaN` prior to imputation.
5. **Upfront Train/Test Split & Imputation:**
   * Created stratified and temporal split masks **before** computing any summary statistics, so no statistic is learned from test data.
   * **Meaning-Based Imputation:** Filled missing `Precipitation(in)` values with `0.0` where `Weather_Category` was `'Clear'` or `'Cloudy'` (rain gauges often leave dry periods blank rather than logging zero). This learns no statistic, so it cannot leak.
   * **Statistical Imputation:** Remaining numeric `NaN`s are imputed inside the cross-validation pipeline (training-fold median); categorical `NaN`s are filled with the constant `'Unknown'`.
6. **Outlier Handling:**
   * Evaluated outliers using $1.5 \times \text{IQR}$ fences and $|z| > 3$ rules on the training split, retaining genuine severe-weather extremes rather than deleting them.

### Stage 3: Exploratory Data Analysis & Hypothesis Testing (M1)
* **Feature Discretization:** Extracted `Hour`, `Weekday`, `Is_Weekend`, `Month`, `Year`, `Season`, and `Time_of_Day`. Created domain-specific weather bins (`Temp_Bin`, `Visibility_Bin`, `Wind_Bin`) and demonstrated Equal-Width vs. Equal-Frequency binning ($4$ bins) on `Temperature(F)`.
* **Hypothesis Test 1 (Categorical Association):**
  * *Test:* Chi-Square Test of Independence between `Weather_Category` and `High_Severity` (Severity $3$ or $4$).
  * *Result:* $\chi^2 = 1751.49$ ($\text{df} = 6$, $p < 0.0001$), Cramér's $V = 0.0594$. Rain ($23.26\%$), Cloudy ($21.70\%$), and Thunderstorm ($20.82\%$) conditions show elevated rates of severe accidents compared to Clear weather ($17.40\%$).
* **Hypothesis Test 2 (Continuous Comparison):**
  * *Test:* Welch's Two-Sample $t$-test and Mann-Whitney $U$ test comparing `Visibility(mi)`, `Wind_Speed(mph)`, and `Temperature(F)` across Minor (Sev $1\text{–}2$) vs. Severe (Sev $3\text{–}4$) crashes.
  * *Result:* `Wind_Speed(mph)` showed both statistical and practical significance ($t = 33.34$, observed gap $= +0.57\text{ mph}$ higher in severe crashes). Large samples ($n \approx 500\text{k}$) can yield tiny $p$-values even when the practical gap is negligible (e.g., `Visibility(mi)` $p = 1.08 \times 10^{-7}$ despite a $0.003\text{ mi}$ mean difference), so effect sizes are reported alongside $p$-values.

### Stage 4: Transformation, Reduction & First Baselines (M2)
* **Scikit-Learn Preprocessing Pipeline:** Built a `ColumnTransformer` that applies scaling to numeric features, `OneHotEncoder(handle_unknown='ignore')` to categorical features, and passes binary road flags through unchanged. The transformer lives inside a `Pipeline`, so it is fitted on training folds only.
* **PCA Dimensionality Reduction Check:** Applied PCA to the scaled numeric features; capturing $\ge 90\%$ of the variance required 5 of 7 components. **Justification for not using PCA in final models:** the numeric space is already low-dimensional, and principal components destroy the domain interpretability required for the interactive risk dashboard.
* **Baseline Classification (macro-$F_1$, stratified test):**
  1. `DummyClassifier(strategy='prior')`: $0.2216$ — the floor.
  2. `DecisionTreeClassifier(max_depth=5, class_weight='balanced')`: $0.2230$.
* **Baseline Association Rules:** Frequent-pattern mining on one-hot encoded conditions to discover which combinations of weather, time of day, and road infrastructure co-occur with `High_Severity == True`.

### Stage 5: Mining (M3)
* **Spatial Hotspot Clustering (Ahad):** DBSCAN with haversine distance on CA & FL crashes, with an `eps` × `min_samples` sensitivity sweep. Loose settings chain whole freeway corridors into mega-clusters (eps $= 0.50$ km, min_samples $= 100$ merges $611,246$ crashes, $37.52\%$ of CA, into one cluster). Final setting **eps $= 0.25$ km, min_samples $= 250$** gives **972 CA hotspots** (mean radius $0.50$ km, covering $52.03\%$ of CA crashes) and **371 FL hotspots** (mean radius $0.36$ km, $65.17\%$ of FL crashes) — $1,343$ in total. MiniBatch $K$-Means at matched $k$ produces much larger zones (mean radius $2.26$ km CA, $2.87$ km FL) and cannot label background crashes as noise.
* **Association Rules (Mubashara):** Apriori/FP-Growth rules for high severity, ranked by lift, mined on the stratified training split ($n = 397,440$; base rate $19.55\%$). Top rule: **Junction + Summer $\rightarrow$ high severity**, lift $1.655$ (train) / $1.572$ (test).
* **Severity Classification (Shahzaib):** Random Forest (stratified test macro-$F_1$ $0.3289$) and LightGBM inside the leakage-safe pipeline, using pre-crash features only.

### Stage 6: Evaluation & Leakage Audit (M4)
* **Cross-Validation:** 5-fold stratified CV on the training split ($n = 397,440$): Decision Tree $0.1928 \pm 0.0163$, Random Forest $0.3678 \pm 0.0011$, **LightGBM $0.4585 \pm 0.0050$** macro-$F_1$. LightGBM stratified-test macro-$F_1$ is $0.4662$.
* **Leakage Ablation:** Adding post-crash `Distance(mi)` inflates LightGBM macro-$F_1$ from $0.4662$ to $0.5308$ ($+0.0646$ stratified; temporal split leaky score $0.4180$). `Distance(mi)` is therefore excluded from the primary model and the app; the ablation is reported as the explicit leakage check.
* **Rules Validation:** Min-support sensitivity, an automated drift filter, and temporal validation (pre-2022 vs. 2022–23 lift). Most top rules are stable; e.g. Weekend + Junction drifted, consistent with a reporting-source shift.

### Stage 7: Web App & Deployment (M3–M4)
* Streamlit app with three tabs matching the three research questions: DBSCAN hotspot map (CA & FL), live pre-crash severity predictor (LightGBM with preset scenarios), and high-risk association rule explorer.
* Deployed on Streamlit Community Cloud from this repository; the app loads `Data/hotspots_ca_fl_dbscan.parquet` and `Models/lgbm_severity_bundle.joblib`.

---

## 3. Bugs, Pitfalls & Issues Resolved

1. **Google Colab RAM Crash on Raw CSV Load:**
   * *Issue:* Loading the full $3\text{ GB}$ CSV (`US_Accidents_March23.csv`) with `pd.read_csv()` spikes RAM above $12\text{ GB}$ and crashes the Colab kernel.
   * *Fix:* Converted the raw dataset to `.parquet`, loaded only selected columns in chunks, performed stratified sampling immediately, and freed memory with `del` + `gc.collect()`.
2. **Mixed ISO-8601 Timestamp Formats in `Start_Time`:**
   * *Issue:* Later records include fractional nanoseconds (`.000000000`), causing standard `pd.to_datetime()` calls to fail with a `ValueError`.
   * *Fix:* Used `pd.to_datetime(df['Start_Time'], format='mixed', errors='coerce')`.
3. **Silent Sensor Duplicates:**
   * *Issue:* `df.duplicated(subset=['ID'])` returned $0$ duplicates, masking thousands of redundant records.
   * *Fix:* Deduplicating on the spatiotemporal event key caught $2,886$ duplicate sensor logs.
4. **FP-Growth Performance vs. Apriori:**
   * *Issue:* Candidate generation on $\approx 400,000$ training rows with $25+$ boolean columns is slow and memory-heavy.
   * *Fix:* FP-Growth compresses transactions into an FP-tree and mines frequent itemsets in seconds on CPU.
5. **DBSCAN Mega-Cluster Chaining:**
   * *Issue:* eps $\ge 0.50$ km merges entire freeway corridors into single clusters covering $37$–$44\%$ of CA crashes — useless as "hotspots".
   * *Fix:* Sensitivity sweep, final eps $= 0.25$ km with min_samples $= 250$ (weighted aggregated grid for memory safety).

---

## 4. Critical Watch-Outs (Viva & Rubric Checklist)

> **IMPORTANT:** Every team member must understand these points for the Week 16–17 individual viva.

### A. Data Leakage (Audited)
1. **`Distance(mi)`** is a post-accident measurement (traffic-queue length the crash caused) and severity is partly derived from it. Including it inflates macro-$F_1$ by $+0.0646$; it is excluded from the primary model, and the ablation is our explicit leakage check.
2. **Preprocessing inside pipelines only:** scaling/encoding/imputation are fitted on training folds inside `Pipeline` + `StratifiedKFold`, never on the full dataframe.
3. **Coordinates** are used for spatial clustering, not as raw inputs to the severity classifier.

### B. Evaluation Metric (Why Accuracy Is Wrong)
* Severity 2 is $79.67\%$ of the data, so always predicting Severity 2 gives $79.67\%$ accuracy and macro-$F_1$ of only $\approx 0.22$.
* We report **macro-$F_1$**, per-class precision/recall, and normalized confusion matrices, so rare Severity 1 ($0.87\%$) and Severity 4 ($2.65\%$) classes count equally.

### C. Spatial Clustering
* Haversine distance requires coordinates in **radians** and eps in radians (km $\div 6371.0088$). Our eps $= 0.25$ km $\approx 3.92 \times 10^{-5}$ rad.
* DBSCAN was chosen over $K$-Means because hotspots are irregular freeway corridors, the number of clusters is unknown in advance, and background crashes should be labeled noise, not forced into a cluster.

### D. Pakistan Context (Required for Final Report)
* **Existing sources:** National Highways & Motorway Police incident logs, provincial Rescue 1122 dispatch records, Pakistan Bureau of Statistics traffic summaries.
* **What is missing:** open geocoded crash-level datasets, automated joins to Pakistan Meteorological Department weather data, and standardized road-infrastructure tags in crash reports. The method transfers to Pakistan; the hotspot locations do not.

---

## 5. Final Status & Deliverables (Week 16)

- [x] Colab notebook: `P13_Hotspot_Miner.ipynb` (runs top-to-bottom on free Colab)
- [x] GitHub repository: notebook, `app.py`, `requirements.txt`, README with run instructions and contribution log, commits from all 3 members
- [x] Web app + dashboard: https://road-accident-hotspot-miner.streamlit.app
- [ ] 5–6 page report
- [ ] Presentation (10 min) + live demo (5 min) + Q&A
- [ ] Individual viva (6–8 min per member)

### Known Limitations
- US-only data; locations do not transfer to Pakistan, the method does.
- Severity is imbalanced and partly a reporting artifact, capping macro-$F_1$.
- Association rules show association, not causation.
- The severity predictor is a pre-crash risk indicator, not a safety guarantee.
