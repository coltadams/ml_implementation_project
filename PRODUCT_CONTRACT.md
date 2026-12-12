# Product contract

## Users and decisions

### Intended users
- **Field agronomists & crop scouts** analyzing corn yield-monitor trials (`lasrosas_corn_yields`) and field disease-presence maps (`endive_footrot`) to plan scouting routes and evaluate site-specific management practices.
- **Forestry & remote-sensing analysts** screening high-resolution satellite imagery segments (`uci_wilt`) to flag potential diseased or wilted tree canopies for ground inspection.
- **Post-harvest quality analysts, packhouse operators, & enologists** sorting fruit lots (`apple_quality`, `date_fruit`) and reviewing wine chemistry profiles (`wine_quality_white`, `wine.data`) for grading, batch consistency, and cultivar verification.
- **Agricultural data scientists & ML engineers** benchmarking and deploying models built on `my_package` across regression, classification, clustering, and dimensionality-reduction workflows.

### Decisions and investigations supported
- **Site-specific yield exploration (Regression):** Modeling how nitrogen application, soil brightness, and topography relate to corn grain yield (`lasrosas_corn_yields`) and how physicochemical metrics relate to sensory white wine ratings (`wine_quality_white`).
- **Disease screening & quality triage (Classification):** Flagging likely wilted tree canopies in satellite imagery (`uci_wilt`), screening apple batches as good vs. bad (`apple_quality`), and classifying date fruit (`date_fruit`) and wine (`wine.data`) cultivars.
- **Feature compression & sensor triage (Representation):** Determining how many principal components (`PCA`) preserve target variance while shrinking high-dimensional measurements (e.g., reducing 34 computer-vision date-fruit features to 6–9 components).
- **Spatial & batch segmentation (Clustering):** Locating dense footrot outbreak pockets while isolating stray single-plant infections (`DBSCAN` vs. `KMeans` on `endive_footrot`), and discovering unlabeled cultivar groupings (`KMeans` on `date_fruit` and `wine.data`).

### Decisions the product must not automate
- **Unattended chemical, fertilizer, or mechanical field intervention:** Must never directly prescribe or execute variable-rate nitrogen applications, fungicide spraying, tree felling, or crop destruction without agronomist or forester sign-off.
- **Binding commercial grading, pricing, or shipment rejection:** Must not serve as the sole contractual or regulatory authority for accepting, discounting, or discarding fruit lots or wine batches.
- **Confirmed biological diagnosis or causal attribution:** Must not diagnose plant pathogens from satellite bands or field coordinates alone, nor treat spatial or statistical associations as proof of causal disease spread or fertilizer response.
- **Cross-region, cross-sensor, or cross-season deployment without recalibration:** Must not automatically score farms, orchards, satellite sensors, camera rigs, or harvest years outside the validated training domain.

---

## Dataset suite

### 1. `lasrosas_corn_yields` (`agridat::lasrosas.corn`)
- **Source:** R `agridat` package via Rdatasets (`https://vincentarelbundock.github.io/Rdatasets/datasets.html`); originally from ASU GeoDa Center / Bongiovanni & Lowenberg-DeBoer (2000) and Anselin et al. (2004).
- **License:** MIT + file LICENSE (`agridat` CRAN package; used with permission of ASU GeoDa Center).
- **Observational unit:** One yield-monitor observation averaged along a strip (~9.8 m spacing) in a commercial corn field in Río Cuarto, Córdoba, Argentina (3,443 observations).
- **Sampling process:** On-farm strip experiment across 6 nitrogen rates and 3 replications (`rep`); strip points averaged to equalize within-strip and between-strip spacing; nitrogen randomization was repeated across reps rather than re-randomized independently.
- **Time boundary:** Two harvest seasons: 1999 and 2001.
- **Feature availability:** `year`, `lat`, `long`, `nitro` (kg/ha), `topo` (topographic zone: `W`, `HT`, `E`, `LO`), `bv` (soil brightness proxy for organic matter), `rep`, and `nf` (`N0`–`N4`) are available pre-harvest; `yield` (quintals/ha) is recorded at harvest.
- **Target or unsupervised question:** **Regression** — predict continuous corn grain `yield` from nitrogen rate, topography, soil brightness, and spatial/seasonal context.
- **Known representativeness limits:** Single Argentine farm over only two seasons with distinct weather regimes (slope effects differed between 1999 and 2001); strong spatial autocorrelation across adjacent points can cause train/test leakage under naive random splitting.

### 2. `uci_wilt_training` and `uci_wilt_testing`
- **Source:** UCI Machine Learning Repository, Dataset ID 285 (`https://archive.ics.uci.edu/dataset/285/wilt`), Johnson et al. (2013).
- **License:** CC BY 4.0.
- **Observational unit:** One segmented pixel patch from pansharpened high-resolution QuickBird satellite imagery (4,839 total segments: 4,339 training, 500 testing).
- **Sampling process:** Pre-split benchmark where the training file has severe class imbalance (74 diseased trees `'w'` vs. 4,265 other land cover `'n'`, ~1.71% positive), while the testing file is a separate stratified random sample of 500 image segments.
- **Time boundary:** Single static remote-sensing snapshot (published 2013; donated to UCI 2014; no timestamps).
- **Feature availability:** 5 continuous spectral and texture features (`GLCM_Pan`, `Mean_G`, `Mean_R`, `Mean_NIR`, `SD_Pan`) extracted from satellite imagery prior to classification.
- **Target or unsupervised question:** **Binary Classification** — detect wilted/diseased trees (`'w'`) versus all other land cover (`'n'`).
- **Known representativeness limits:** Extreme training class imbalance (~1.71% positive) and prior-probability shift between training and stratified test sets; limited to one QuickBird sensor, study area, and canopy/lighting condition.

### 3. `apple_quality`
- **Source:** Kaggle Apple Quality dataset via public GitHub mirror (`https://github.com/faris771/Apple_Quality_Classifier/blob/master/dataset/apple_quality.csv`).
- **License:** Public Kaggle/GitHub release `[Confirm exact upstream license, e.g., CC0 / CC BY 4.0]`.
- **Observational unit:** One individual apple (4,000 valid samples, plus 1 trailing metadata/NaN footer row in the raw CSV that must be dropped during cleaning).
- **Sampling process:** Near-balanced binary-labeled tabular dataset (`good` vs. `bad`) with pre-scaled continuous scores and no documented orchard or cultivar sampling protocol.
- **Time boundary:** Static snapshot with no harvest dates or timestamps.
- **Feature availability:** 7 numeric fruit metrics (`Size`, `Weight`, `Sweetness`, `Crunchiness`, `Juiciness`, `Ripeness`, `Acidity`); identifier `A_id` is excluded from modeling.
- **Target or unsupervised question:** **Binary Classification** — classify each apple as `good` or `bad`.
- **Known representativeness limits:** Features are pre-standardized in undocumented units and lack realistic sensor noise, orchard provenance, cultivar tags, and seasonal variation; raw file contains a malformed trailing row.

### 4. `date_fruit`
- **Source:** Murat Köklü, Kursun, Taspinar, & Cinar (2021), `https://www.muratkoklu.com/datasets/`, DOI: `10.1155/2021/4793293`.
- **License:** Public academic research dataset `[Confirm exact reuse terms on muratkoklu.com]`.
- **Observational unit:** One individual date fruit (898 fruits total).
- **Sampling process:** Controlled computer-vision imaging across 7 genetic date varieties (`BERHI`, `DEGLET`, `DOKOL`, `IRAQI`, `ROTANA`, `SAFAVI`, `SOGAY`).
- **Time boundary:** Static snapshot (published 2021; no timestamps).
- **Feature availability:** 34 numeric morphological (12), shape (4), and color/texture (18) features extracted from imaging prior to modeling; wide scale disparity requires `normalize_data`.
- **Target or unsupervised question:** **Representation (`PCA`)**, **Clustering (`KMeans`, `Class` held out)**, and **Multiclass Classification** (`Class`, 7 cultivars).
- **Known representativeness limits:** Single laboratory camera/lighting setup; notable class imbalance (`DOKOL`: 204 / 22.72% vs. `BERHI`: 65 / 7.24%); covers only 7 cultivars with no field or storage variation.

### 5. `wine_quality_white`
- **Source:** UCI Machine Learning Repository, Dataset ID 186 (`https://archive.ics.uci.edu/dataset/186/wine+quality`), Cortez et al. (2009).
- **License:** CC BY 4.0.
- **Observational unit:** One white Portuguese "Vinho Verde" wine sample (4,898 rows total, including 937 exact duplicate rows).
- **Sampling process:** Physicochemical laboratory assays paired with median sensory quality ratings from wine experts on wines certified in northern Portugal.
- **Time boundary:** Static historical collection (donated 2009; no vintage timestamps in file).
- **Feature availability:** 11 continuous physicochemical features (`fixed acidity`, `volatile acidity`, `citric acid`, `residual sugar`, `chlorides`, `free sulfur dioxide`, `total sulfur dioxide`, `density`, `pH`, `sulphates`, `alcohol`) available prior to sensory scoring.
- **Target or unsupervised question:** **Regression** — predict continuous/ordinal sensory `quality` score (0–10); optionally **Classification** if binarized/binned by quality tier.
- **Known representativeness limits:** Heavily concentrated in mid-range scores (5–6) with very few extreme scores (3 or 9); exact duplicate rows risk train/test leakage if not deduplicated before splitting; restricted to white Vinho Verde from one Portuguese region without grape variety or price metadata.

### 6. `wine.data`
- **Source:** UCI Machine Learning Repository, Dataset ID 109 (`https://archive.ics.uci.edu/dataset/109/wine`), Aeberhard, Coomans, & de Vel (1991).
- **License:** CC BY 4.0.
- **Observational unit:** One wine sample (178 samples total).
- **Sampling process:** Chemical analysis of wines from 3 distinct grape cultivars grown in the same Italian region.
- **Time boundary:** Static historical snapshot (published 1991; no timestamps).
- **Feature availability:** 13 continuous chemical measurements (alcohol, malic acid, ash, magnesium, phenols, flavanoids, proline, etc.), requiring `normalize_data` before distance-based or variance-based modeling.
- **Target or unsupervised question:** **Clustering (`KMeans`, target held out)**, **Representation (`PCA`)**, and **Multiclass Classification** (3 grape cultivars).
- **Known representativeness limits:** Small sample size (`n = 178`), single Italian wine-growing region, and 1991 production cohort.

### 7. `endive_footrot` (`agridat::besag.endive`)
- **Source:** R `agridat` package via Rdatasets (`https://vincentarelbundock.github.io/Rdatasets/datasets.html`), Julian Besag (1977).
- **License:** MIT + file LICENSE (`agridat` CRAN package).
- **Observational unit:** One commercially grown endive plant on a 14 × 179 field lattice (2,506 total plants; 387 diseased = 15.44% incidence).
- **Sampling process:** Complete spatial field census recording row/column position and binary footrot presence.
- **Time boundary:** Single cross-sectional field inspection (published 1977; no temporal disease-spread tracking).
- **Feature availability:** 2 spatial coordinates (`col`, `row`) and binary `disease` flag; filtered to diseased plants without normalization so Euclidean distances preserve physical plant spacing.
- **Target or unsupervised question:** **Unsupervised Clustering (`DBSCAN` vs. `KMeans`)** — detect contiguous footrot outbreak pockets and isolate stray single-plant infections (`-1` noise).
- **Known representativeness limits:** Single field, crop, and pathogen on a discrete integer grid; lacks soil, drainage, and weather covariates; diffuse density transitions limit crisp separation under a single `eps` value.

---

## Task-algorithm matrix

| # | Algorithm | Regression | Classification | Clustering | Representation / Dim. Reduction | Explicit Exclusions & Mathematical Justification |
| :-: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | **Linear Regression** | **Yes** | No | No | No | **Excluded from Classification:** Produces unbounded continuous outputs `(-∞, +∞)` that violate probability bounds `[0, 1]`, and squared-error loss penalizes confident correct classifications. **Excluded from Clustering/Representation:** Requires a continuous supervised target `y`. |
| 2 | **Logistic Regression** | No | **Yes** | No | No | **Excluded from Regression:** Sigmoid/softmax link restricts outputs to class probabilities in `(0, 1)` rather than arbitrary real scalars. **Excluded from Clustering/Representation:** Minimizes cross-entropy against discrete target labels `y`. |
| 3 | **Neural Network** (MLP) `[Confirm architecture]` | **Yes** | **Yes** | No | Conditional (hidden embeddings only) | **Excluded from Clustering:** Standard supervised backpropagation requires target labels `y` and a supervised loss (MSE/cross-entropy). **Excluded from standalone Representation:** Not an unsupervised orthogonal projection unless redesigned as an autoencoder. |
| 4 | **K-Nearest Neighbors (KNN)** | **Yes** | **Yes** | No | No | **Excluded from Clustering:** Non-parametric supervised estimator that averages or votes over labeled training neighbors rather than partitioning unlabeled data. **Excluded from Representation:** Retains the original feature space without learning lower-dimensional basis vectors. |
| 5 | **Classification and Regression Trees (CART)** | **Yes** | **Yes** | No | No | **Excluded from Clustering/Representation:** Recursive axis-aligned splits choose thresholds by minimizing supervised node impurity (Gini/entropy) or target variance (MSE), which requires ground-truth `y`. |
| 6 | **Random Forests** | **Yes** | **Yes** | No | No | **Excluded from Clustering/Representation:** Bagged ensemble of supervised CART models aggregating target votes or means; requires ground-truth `y` and does not learn latent coordinates or unlabeled partitions. |
| 7 | **Additional Ensemble Method** `[Confirm: e.g., Gradient Boosting / AdaBoost]` | **Yes** (Gradient Boosting) / Conditional (AdaBoost) | **Yes** | No | No | **Excluded from Clustering/Representation:** Sequential boosting fits weak learners to supervised gradients/residuals or misclassified sample weights, requiring ground-truth `y`. *(Note: if AdaBoost is implemented strictly for discrete labels, mark Regression as `No` because exponential margin loss targets `{-1, +1}` labels.)* |
| 8 | **PCA** | No | No | No | **Yes** | **Excluded from Regression, Classification, and Clustering:** Unsupervised orthogonal linear transformation maximizing feature variance via covariance eigendecomposition; produces neither target predictions nor cluster labels, and acts strictly as an upstream feature compressor. |
| 9 | **K-Means Clustering** | No | No | **Yes** | No | **Excluded from Regression/Classification:** Minimizes within-cluster squared Euclidean distance (inertia) without using target `y`; aligning clusters to held-out labels is strictly post-hoc evaluation. **Excluded from Representation:** Outputs discrete Voronoi cluster IDs rather than continuous orthogonal axes. |
| 10 | **DBSCAN** | No | No | **Yes** | No | **Excluded from Regression/Classification:** Unsupervised and transductive—groups points via `eps`-density reachability and flags sparse points as `-1` noise, with no parametric prediction rule for unseen test samples. **Excluded from Representation:** Outputs discrete cluster/noise assignments rather than continuous latent features. |

---

## Evaluation contract

All split policies, metrics, baselines, selection rules, and failure thresholds below are fixed **before** evaluating final test sets.

### Data split roles
- **Standard supervised datasets (`apple_quality`, `date_fruit`, `wine_quality_white`, `wine.data`):** Fixed-seed **60% train / 20% validation / 20% final test** split (stratified by class for classification; deduplicated before splitting on `wine_quality_white` to prevent exact-row leakage; drop the malformed footer row in `apple_quality` prior to splitting).
- **Pre-split remote-sensing benchmark (`uci_wilt`):** Keep `uci_wilt_testing` untouched as the final test set; split `uci_wilt_training` **80% train / 20% validation** (stratified) for model tuning and threshold selection.
- **Spatially structured yield trial (`lasrosas_corn_yields`):** Use **group/block-aware splits** (grouped by strip/replication or held-out year `1999 -> 2001` stress test alongside grouped CV) so adjacent 9.8 m strip neighbors do not leak across train and test sets.
- **Leakage guard:** Fit `normalize_data` statistics, `PCA` eigenvectors, and any imputation strictly on the training split and apply unchanged to validation and test splits.
- **Unsupervised tasks (`PCA`, `KMeans`, `DBSCAN`):**
  - `PCA`: Fit on training split; report variance retention and standardized reconstruction MSE on validation/test splits.
  - `KMeans`: Fit without labels; evaluate internal metrics and multi-seed stability; use held-out labels (`date_fruit`, `wine.data`) strictly for post-hoc alignment reporting.
  - `DBSCAN`: Transductive full-field evaluation (`endive_footrot`) using spatial diagnostics and `(eps, min_samples)` sensitivity sweeps rather than unseen-point inference.

### Primary and secondary metrics
- **Regression (`lasrosas_corn_yields`, `wine_quality_white`):** Primary: **RMSE**; Secondary: **MAE**, **R²**, residual-vs-predicted diagnostics.
- **Binary Classification (`uci_wilt`, `apple_quality`):**
  - `uci_wilt` (severely imbalanced): Primary: **PR-AUC** and **minority-class (`'w'`) F1**; Secondary: Recall at fixed false-positive budget, ROC-AUC, confusion matrix.
  - `apple_quality` (near-balanced): Primary: **F1** and **ROC-AUC**; Secondary: Accuracy, Precision, Recall.
- **Multiclass Classification (`date_fruit`, `wine.data`):** Primary: **Macro-F1** (prevents majority classes like `DOKOL` from masking minority errors); Secondary: Accuracy, per-class Recall, confusion matrix.
- **Representation (`PCA`):** Primary: **Cumulative explained variance ratio** and **standardized reconstruction MSE**; Secondary: downstream `KMeans`/classifier metric parity vs. full features.
- **Clustering (`KMeans`, `DBSCAN`):** Primary: **Silhouette score** (computed over non-noise points for `DBSCAN`) and cluster-size / noise-ratio balance; Secondary: mean distance to cluster center and post-hoc majority-vote alignment where ground-truth labels exist.

### Uncertainty evidence
- **Supervised models:** Report 5-fold CV mean ± std (group-aware for `lasrosas_corn_yields`, stratified for classification) on development data, plus **1,000-resample bootstrap 95% confidence intervals** on final test metrics.
- **Stochastic models (Neural Network, Random Forest, `KMeans`):** Report mean ± std across at least 10 fixed random seeds.
- **Density clustering (`DBSCAN`):** Report a parameter sensitivity grid across `eps` and `min_samples` (cluster count, noise percentage, largest/smallest cluster size).

### Baselines
- **Regression:** Dummy mean predictor + standardized Linear Regression.
- **Classification:** Majority-class dummy classifier (e.g., 22.72% accuracy on `date_fruit`; ~98.3% trivial accuracy on `uci_wilt_training` with 0.00 diseased recall) + standardized Logistic Regression.
- **Representation (`PCA`):** Full normalized feature matrix (e.g., all 34 `date_fruit` features).
- **Clustering (`DBSCAN`):** `KMeans` with `k` matched to the discovered `DBSCAN` cluster count on the same coordinate matrix.

### Selection rules
- Select model family, preprocessing (`raw` vs. `PCA`), classification decision threshold (especially for `uci_wilt`), and hyperparameters **exclusively using validation metrics**.
- **Tie-breaker:** When candidates fall within 1 standard error (or overlapping 95% CIs) on the primary validation metric, prefer the simpler, faster, or lower-dimensional model (e.g., 6–9 PCs over 34 features, or Logistic Regression over a deeper ensemble).
- Evaluate the final test set **once** after all configurations and thresholds are frozen.

### Pre-registered failure thresholds
A model or pipeline **fails release verification** if any of the following occur:
- **Unit & parity failure:** Any `unittest`/`pytest` check in `my_package` (including `scikit-learn` parity tests in `pca_test.py` and `dbscan_test.py`) fails.
- **Baseline failure:** Final test primary metric fails to beat the dummy baseline with a non-overlapping 95% confidence interval.
- **Severe-imbalance floor (`uci_wilt`):** Diseased-tree (`'w'`) recall `< 0.70` or minority-class F1 `< 0.65` on `uci_wilt_testing`.
- **Classification floors:** `date_fruit` test Macro-F1 `< 0.85` (or worst single-cultivar recall `< 0.70`); `apple_quality` test F1 `< 0.80`; `wine.data` test Macro-F1 `< 0.90`.
- **Regression floors:** Final test `R² <= 0.0` or RMSE fails to improve on the dummy mean predictor by at least 10% (`lasrosas_corn_yields` and `wine_quality_white`).
- **PCA compression floor (`date_fruit`):** Retaining `>= 95%` variance requires more than 50% of original features, OR downstream model performance drops by more than `2.0` percentage points relative to the full 34-feature baseline.
- **DBSCAN degeneracy floor (`endive_footrot`):** All diseased plants collapse into `<= 1` cluster, noise exceeds `50%` of diseased plants, or noise equals `0%`.

---

## System interfaces

`[Confirm: Update file paths, CLI commands, and hosting choices below to match your product repo.]`

- **Database boundary:** Local SQLite database (`data/app.db`) `[Confirm: or PostgreSQL]` storing dataset checksums, training runs, validation/test metrics, and inference audit logs. Raw CSV files under `data/` remain immutable and read-only; model code accesses persisted state strictly through a typed storage layer (`src/storage/db.py`), never via embedded SQL inside algorithm modules.
- **Training command:** Single reproducible CLI entrypoint pinned to a config file and seed: `python -m src.train --config configs/<task>.yaml --seed 777`. Validates schema, runs preprocessing (`normalize_data`, optional `PCA`) and `my_package` estimators, checks pre-registered failure thresholds, and registers a versioned artifact only if checks pass.
- **Experiment artifact:** Written immutably to `artifacts/<run_id>/` containing:
  - `model.json` / `model.npz` (serialized parameters, scaler stats, `PCA` components/mean, tree structures, or cluster centers—avoiding untrusted raw `pickle`).
  - `manifest.json` (git commit SHA, `my_package` / `rice_dsm` version, dataset SHA-256 hash, feature list/order, hyperparameters, UTC timestamp).
  - `metrics.json` (CV stats, test metrics, 95% bootstrap CIs, confusion matrices, or DBSCAN sensitivity grid).
- **Prediction API:** FastAPI service (`src/api/main.py`) exposing:
  - `GET /health` — reports liveness, active `run_id`, and package version.
  - `POST /predict/{task}` — validates JSON feature payloads via Pydantic (exact schema, finite numeric values, bounded batch size) and returns predictions, probabilities/margins or centroid distances, uncertainty metadata, and `run_id`.
  - `POST /cluster/field` — accepts a batch of diseased `(col, row)` field coordinates plus bounded `(eps, min_samples)` parameters for transductive `DBSCAN` outbreak mapping.
- **User interface:** Streamlit web application (`src/ui/app.py`) `[Confirm: or React/Jupyter UI]` enabling CSV uploads and single-sample forms, interactive visualizations (PCA projections, field outbreak maps, confusion matrices), explicit uncertainty/noise flags, and downloadable summary tables. Communicates exclusively through the Prediction API.
- **Deployment environment:** Containerized Python 3.11+ image (`Dockerfile` + lockfile via `uv sync --frozen` or pinned `requirements.txt`), run locally via `docker compose up` or hosted on a single-service container platform `[Confirm: e.g., Render / Fly.io / Railway / local Docker]`.
- **Logs:** Structured JSON logs to `stdout` capturing `timestamp`, `level`, `endpoint`, `task`, `run_id`, `latency_ms`, batch row count, and validation error codes (excluding secrets and raw geolocation/PII).
- **Metrics:** Operational metrics (request volume, HTTP 4xx/5xx error rate, p50/p95 latency) and data/model health metrics (schema/NaN rejection rate, feature z-score drift vs. training `normalize_data` stats, PCA reconstruction MSE drift, `uci_wilt` positive prediction rate shift, and `DBSCAN` noise-ratio shift).
- **Alerts:** Triggered when 5xx rate `> 2%` over 5 minutes, p95 latency `> 500 ms`, invalid-input rejection rate `> 5%`, batch mean PCA reconstruction MSE exceeds `2×` validation baseline, or `uci_wilt` flagged-wilt rate drifts outside expected bounds. `[Confirm: alert channel such as log webhook, GitHub issue, or email/Slack.]`
- **Rollback path:** Model artifacts are immutable and selected via an active pointer (`ACTIVE_MODEL_RUN_ID` env var or `artifacts/active.json`). To roll back, repoint `ACTIVE_MODEL_RUN_ID` to the last known-good `run_id`, restart the service container, and confirm `GET /health` and smoke-test predictions match the previous release.

---

## Responsible-use boundary

- **Privacy:** All 7 benchmark datasets contain plant, fruit, wine, or anonymized satellite-segment measurements with no personally identifiable information (PII). However, `lasrosas_corn_yields` includes farm latitude/longitude coordinates, and real-world deployment of yield monitors, disease maps, or satellite imagery involves commercially sensitive land-parcel data; production use must strip grower identifiers, restrict access by role, and suppress raw parcel coordinates from public logs and artifacts.
- **Security:** Enforce strict schema, finiteness, and range guards at both API and `my_package` model boundaries (matching the input checks in `pca.py` and `dbscan.py`), bound request sizes to prevent quadratic distance DoS in `DBSCAN`/`KNN`, pin dependencies via lockfile, prohibit loading untrusted `pickle` files, and store credentials only in environment variables.
- **Fairness:** Severe class imbalance in `uci_wilt` (~1.71% diseased trees in training), moderate cultivar imbalance in `date_fruit` (`DOKOL` > 3× `BERHI`), and extreme score rarity in `wine_quality_white` (scores 3 and 9) create systematic risk of under-serving rare classes or niche cultivars; Macro-F1, PR-AUC, and per-class recall floors guard against accuracy masking. Single-region datasets (`lasrosas_corn_yields`, `wine_quality_white`, `wine.data`, `endive_footrot`) will not generalize fairly across unrelated regions or farming systems and must display dataset-scope disclaimers.
- **Misuse:** Users may over-interpret `DBSCAN` clusters as verified pathogen boundaries, apply models trained on pre-scaled `apple_quality` data to raw uncalibrated orchard sensors, or treat `lasrosas_corn_yields` correlations as universal fertilizer prescriptions. Outputs must be explicitly labeled as **decision-support estimates** with domain-scope notices, and out-of-schema inputs must be rejected rather than silently coerced.
- **Uncertainty:** Every model response must surface reliability cues alongside point estimates—class probabilities/margins for classifiers, bootstrap prediction intervals or residual error bands for regressors, reconstruction MSE for `PCA`, centroid distances for `KMeans`, and explicit `-1` noise tags plus core/border counts for `DBSCAN`.
- **Human-oversight requirements:** All scouting dispatches, fertilizer or pesticide decisions, tree-wilt removals, and commercial fruit/wine grading actions require review and approval by a qualified agronomist, forester, or QA specialist. The UI must expose raw input features alongside model outputs and allow frictionless manual override.
- **What a successful technical demonstration does not prove:** Passing unit tests, clearing validation floors, and beating baselines on these 7 datasets **does not prove**:
  1. **External validity** across new farms, regions, climates, vintages, satellite sensors, lighting rigs, or unseen cultivars (especially given pre-scaled `apple_quality` features and single-field/single-farm trials).
  2. **Causal validity** (e.g., nitrogen-yield regressions do not isolate weather/soil confounders, and footrot clusters do not prove a specific transmission pathway).
  3. **Economic or agronomic ROI** in live commercial agriculture, forestry, or packhouse operations.
  4. **Readiness for autonomous actuation** or compliance with food-safety, environmental, or agricultural grading standards.