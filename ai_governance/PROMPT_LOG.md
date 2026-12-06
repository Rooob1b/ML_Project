Robin - 18/11/26 - Exploration of data

Target file: src/01_eda_and_validation_setup.py (do not modify any other files).
Context: Strictly follow @PROJECT_GUIDELINES.md and @GEMINI.md. Do NOT read data/airfoil_self_noise.dat raw into context; inspect it only through the Python script.

Task: Implement a modular, deterministic (RANDOM_SEED = 42) EDA and validation-audit script for the NASA Airfoil Self-Noise continuous regression dataset, strictly following the workflow (Understand -> Clean -> Split -> Transform -> Learn -> Evaluate). Do NOT fit any scalers, imputers, or models in this script.

1. Data Loading & Physical Plausibility Audit (Accuracy & Completeness):
- Resolve project root dynamically using pathlib.Path(__file__).resolve().parents[1] so the script runs from any working directory.
- Load data/airfoil_self_noise.dat (whitespace-delimited, no header) with exact schema: ['frequency', 'angle_of_attack', 'chord_length', 'free_stream_velocity', 'suction_side_displacement_thickness', 'scaled_sound_pressure_level'].
- Assert shape (1503, 6), check dtypes, missing values, and exact duplicates.
- Run physical domain sanity checks to separate impossible values from valid extremes: verify frequency > 0, chord_length > 0, free_stream_velocity > 0, suction_side_displacement_thickness > 0, and angle_of_attack >= 0. Log pass/fail counts.

2. Statistical Diagnostics, Non-Linear Relevance & Explicit Fallbacks:
- Compute descriptive stats (mean, std, median, IQR, skewness, kurtosis) and export a clean summary table to report/tables/eda_summary.csv for LaTeX reuse.
- Run Shapiro-Wilk normality tests (alpha = 0.05) on all 6 variables. Fallback rule: if p < 0.05 for any variable, explicitly log the violation, use Spearman rank correlation as the primary monotonic metric (report Pearson only for contrast), and flag features with |skewness| > 1.0 as candidates for inside-Pipeline log/power transforms.
- Compute Mutual Information (sklearn.feature_selection.mutual_info_regression, random_state=42) between the 5 features and the target as a filter-method diagnostic to capture non-linear / non-monotonic dependencies (e.g., frequency vs SPL) that correlation misses. Print a ranked comparison table (Pearson vs Spearman vs Mutual Information) and note explicitly that any actual feature selection must happen inside CV folds during modeling.
- Compute VIF (statsmodels.stats.outliers_influence.variance_inflation_factor) on the 5 features to diagnose multicollinearity (especially angle_of_attack vs suction_side_displacement_thickness).
- Quantify statistical outliers via the 1.5 * IQR rule per column and check target tail coverage (deciles / extreme dB regimes) and sample balance across discrete experimental levels (chord_length, free_stream_velocity). Constraint: report counts and physical ranges only — do NOT drop any rows (valid extreme aerodynamic regimes must be preserved).

3. Experimental Grouping & Data Leakage Audit:
- Define aerodynamic configuration groups using the 4-tuple ['angle_of_attack', 'chord_length', 'free_stream_velocity', 'suction_side_displacement_thickness']. Print total unique groups and min/median/max sweep lengths.
- Quantify leakage: compare KFold(n_splits=5, shuffle=True, random_state=42) vs GroupKFold(n_splits=5) by printing, for each fold, the percentage of validation rows whose aerodynamic configuration also appears in the training fold (expected: ~100% for KFold vs 0% for GroupKFold).

4. Publication-Ready Figures (saved to report/figures/, 300 DPI, plt.close() after save, no plt.show()):
- 01_distributions.png: Histograms + KDE of all 6 variables + log10(frequency) with physical units on axes.
- 02_spearman_correlation.png: Annotated lower-triangle Spearman correlation heatmap.
- 03_feature_relevance.png: Side-by-side horizontal bar chart comparing |Spearman rho| vs Mutual Information score for each feature against scaled_sound_pressure_level.
- 04_acoustic_spectra.png: scaled_sound_pressure_level (dB) vs frequency (Hz, log x-axis) colored by angle_of_attack for a fixed chord length (0.3048 m) and velocity (71.3 m/s).

5. Code Quality Constraints:
- Decompose into small, single-responsibility functions with Python type hints and concise docstrings, orchestrated under if __name__ == "__main__":.
- Create output directories (report/figures, report/tables) automatically with mkdir(parents=True, exist_ok=True).



---



Robin - 18/11/26 - Preprocessing and Baseline

Act as a senior Machine Learning engineer working on the NASA Airfoil Self-Noise regression project (supervised regression, target: scaled_sound_pressure_level in dB).

Create the script `src/02_preprocessing_and_baseline.py` following strict anti-leakage and reproducibility engineering standards.

### 1. Strict Guardrails & Constraints
- Set `RANDOM_SEED = 42` for Python, NumPy, and all stochastic estimators/splitters.
- Resolve paths dynamically from `Path(__file__).resolve().parents[1]` (must run cleanly from repo root or `src/`).
- Load `data/airfoil_self_noise.dat` (1503 rows x 6 columns, whitespace-separated, no header) using the exact schema from `01_eda_and_validation_setup.py`:
  `["frequency", "angle_of_attack", "chord_length", "free_stream_velocity", "suction_side_displacement_thickness", "scaled_sound_pressure_level"]`.
- Define aerodynamic configuration `groups` by grouping on the 4 non-frequency features:
  `["angle_of_attack", "chord_length", "free_stream_velocity", "suction_side_displacement_thickness"]` (106 unique groups).
- NEVER fit any transformer, scaler, or model on the full dataset or on the test set. Every preprocessing step MUST live inside a `sklearn.pipeline.Pipeline` / `ColumnTransformer`.
- Do NOT drop any rows or outliers (all 1,503 rows are physically valid).

### 2. Data Splitting & Leakage Verification
1. Hold-out split: Use `GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)` on `(X, y, groups)` to create `X_train, X_test, y_train, y_test, groups_train, groups_test`.
2. Assert programmatically that `set(groups_train).isdisjoint(set(groups_test))` (0% group overlap) and print train/test row counts and unique group counts.
3. Cross-validation protocol on `X_train` only: Use `GroupKFold(n_splits=5)` passed with `groups=groups_train`.
4. Leave `X_test, y_test` completely untouched during CV model comparison; only evaluate the final selected baseline pipelines on `X_test` once at the very end for an unbiased hold-out sanity check (clearly labeled as "Hold-out Test").

### 3. Preprocessing Pipelines (Justified by Step 1 EDA)
Build two reusable `ColumnTransformer` preprocessors:
- `prep_scale_only`: `StandardScaler()` on all 5 numeric features.
- `prep_log_and_scale`: Apply `FunctionTransformer(np.log1p, validate=False)` followed by `StandardScaler()` to the two highly skewed features (`frequency`, `suction_side_displacement_thickness`), and `StandardScaler()` to the remaining 3 features (`angle_of_attack`, `chord_length`, `free_stream_velocity`).

### 4. Baseline Models to Benchmark (5-Fold GroupKFold)
Evaluate the following 6 pipelines using `cross_validate(..., cv=GroupKFold(n_splits=5), groups=groups_train, return_train_score=True)` with `RMSE`, `MAE`, and `R2`:
1. `Dummy_Mean`: `DummyRegressor(strategy="mean")`
2. `OLS_Raw`: `LinearRegression()` (no scaling, no log transform)
3. `OLS_LogScaled`: `prep_log_and_scale` + `LinearRegression()`
4. `Ridge_LogScaled`: `prep_log_and_scale` + `Ridge(alpha=1.0, random_state=42)`
5. `DecisionTree_Unconstrained`: `DecisionTreeRegressor(random_state=42)` (to explicitly illustrate high variance / overfitting)
6. `DecisionTree_Regularized`: `DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=42)` (controlled complexity baseline)

Also run a brief leakage-contrast check on `OLS_LogScaled` and `DecisionTree_Regularized` comparing `GroupKFold(5)` vs naive `KFold(5, shuffle=True, random_state=42)` CV RMSE on `X_train`, and print the delta to quantify how much naive KFold underestimates generalization error.

### 5. Outputs & Publication-Ready Artifacts
1. Print a clean comparison table with: `model`, `cv_train_rmse`, `cv_val_rmse`, `cv_val_rmse_std`, `cv_val_mae`, `cv_val_r2`, `overfit_gap_rmse` (`cv_val_rmse - cv_train_rmse`), and `test_rmse`, `test_mae`, `test_r2`.
2. Export the full summary table to `report/tables/baseline_results.csv`.
3. Generate and save 2 figures (300 DPI, call `plt.close()` after each) in `report/figures/`:
   - `05_baseline_train_vs_val_rmse.png`: Grouped horizontal bar chart comparing CV Train RMSE vs CV Validation RMSE (with ±1 SD error bars on validation) for all 6 baseline models, clearly highlighting underfitting vs overfitting.
   - `06_baseline_residuals.png`: Side-by-side diagnostic plot (Predicted vs Actual dB, and Residuals vs Predicted dB) on the hold-out test set for the best linear baseline (`Ridge_LogScaled`) vs `DecisionTree_Regularized`.

Run `python src/02_preprocessing_and_baseline.py` to verify exit code 0 and confirm all tables and figures are created cleanly.



---



Robin - 18/11/26 - Week 1 Comprehension Guide: Project Scoping, Aeroacoustic Intuition & Anti-Leakage Framing

Act as a Machine Learning mentor helping a pair of Aerospace & Defense engineering students (Robin Bonsigne & David Soares Amaral, ESILV ML Course MESIIN470226) understand and structure their **Week 1 Project Specification** (target length: 2–3 pages, worth 15% of the grade) on the **NASA Airfoil Self-Noise** dataset.

### Strict Scope & Operating Guardrails (Comprehension Mode — Week 1 Only)
- **Pedagogical Role Only:** Do NOT write Python scripts, generate figures, or read raw data files into context. Explain every concept in clear, accessible, non-jargon language so I can write the document in my own words and defend every choice orally.
- **Stay Strictly Within Week 1:** Follow `@PROJECT_GUIDELINES.md`. Do NOT run Week 2 EDA/baseline benchmarks or propose Week 3 feature engineering (no Strouhal/Reynolds formulas, no hyperparameter tuning, no ensemble/deep models). Focus exclusively on **Project Definition, Problem Formalization, Dataset Suitability, Baseline Strategy, and Evaluation Framing**.
- **Language:** Respond in English (mandatory for all project deliverables).

### Walkthrough Required (Organized Across the Week 1 Specification Sections)
Walk me through the reasoning, intuition, and exact technical framing for each section I need to write:

1. **Context, Business Motivation & Aerospace Relevance:**
   - Explain clearly why airfoil self-noise on a NACA 0012 blade matters in aerospace engineering (approach/landing noise, rotorcraft, drones) and why an ML surrogate model adds value compared to costly wind-tunnel campaigns or high-fidelity CFD simulations.
2. **Problem Formalization (Supervised Tabular Regression):**
   - Explain in plain terms how this physical problem maps to a supervised regression task ($\mathbf{x} \in \mathbb{R}^5 \rightarrow y \in \mathbb{R}$), distinguishing continuous inputs from the target (`scaled_sound_pressure_level` in dB) and clarifying why classification/imbalanced-data techniques (like SMOTE) do not apply here.
3. **Dataset Description & Physical Intuition of the 6 Variables:**
   - Summarize the UCI ML Repository / NASA (Brooks, Pope, and Marcolini, 1989) dataset (1,503 instances, 6 continuous numerical columns, 0 missing values).
   - Give me a simple, intuitive physical explanation of what each of the 5 features (`frequency` [Hz], `angle_of_attack` [°], `chord_length` [m], `free_stream_velocity` [m/s], `suction_side_displacement_thickness` [m]) represents physically on a wing and how each intuitively affects noise generation.
4. **Early Methodological Risk Identification (Experimental Grouping & Data Leakage):**
   - Explain why the dataset is NOT 1,503 independent measurements, but frequency sweeps recorded across discrete wind-tunnel aerodynamic setups.
   - Give me a concrete analogy explaining what **data leakage** would look like if we used a naive random train/test split here, and how planning a group-aware split in Week 2 protects generalization.
5. **Initial Baseline & Evaluation Strategy (Metrics & Reference Models):**
   - Explain *why* a simple, reproducible baseline (e.g., mean predictor, linear regression, or a simple decision tree) must be defined before trying complex algorithms.
   - Compare the intuition behind **RMSE**, **MAE**, and **$R^2$** in decibels (dB) so I can justify why all three are complementary in our evaluation plan.
6. **4-Week Work Plan & Module Ownership (`CONTRIBUTIONS.md`):**
   - Propose a realistic 4-week milestone breakdown and a clean split of pipeline ownership between two teammates so each student can independently defend their code during the 3-minute oral check.

### Oral Defense Check ("What-If" Questions)
End with **3 short "What-If" questions** a professor might ask during our Week 1/final defense (e.g., on dataset suitability, leakage risk, or metric choice) along with concise, model answers.



---



Robin - 25/11/26 - Model Development & Tuning

Target file: `src/03_feature_engineering_and_modeling.py` (do not modify any other existing files).
Context: Strictly follow `@PROJECT_GUIDELINES.md` and `@GEMINI.md`. Do NOT read `data/airfoil_self_noise.dat` raw into context; inspect it only through the Python script.

Task: Build a modular, deterministic (`RANDOM_SEED = 42`) feature engineering, model benchmarking, feature selection, and hyperparameter tuning script for the NASA Airfoil Self-Noise regression dataset.

### 1. Strict Anti-Leakage & Split Consistency
- Resolve paths dynamically from `Path(__file__).resolve().parents[1]` (must run cleanly from repo root or `src/`).
- Load `data/airfoil_self_noise.dat` with the exact 6-column schema and 106 aerodynamic configuration `groups` from Steps 1–2 (retain all 1,503 rows).
- Replicate the EXACT hold-out split from Step 2: `GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)` on `(X, y, groups)` and assert `set(groups_train).isdisjoint(set(groups_test))`.
- **CRITICAL GUARDRAIL:** Do NOT evaluate, tune, or select models on `X_test, y_test` in this script. Keep `X_test, y_test` strictly locked for Step 4 (`04_final_evaluation_and_interpretability.py`). All benchmarking, ablation, feature selection, and tuning MUST run strictly on `X_train, y_train` using `GroupKFold(n_splits=5)` with `groups=groups_train`.

### 2. Physics-Informed Feature Engineering (Inside Pipeline)
Implement a custom stateless sklearn transformer `AeroacousticFeatureEngineer(BaseEstimator, TransformerMixin)` (no fitting on data, safe inside any Pipeline) that keeps the 5 raw features and adds physically grounded aeroacoustic features (directly fixing Step 2's ineffective `log1p` on small-scale features):
- `log10_frequency`: `np.log10(frequency)` (strictly > 0)
- `log10_displacement_thickness`: `np.log10(suction_side_displacement_thickness)` (strictly > 0)
- `strouhal_chord`: `(frequency * chord_length) / free_stream_velocity`
- `strouhal_thickness`: `(frequency * suction_side_displacement_thickness) / free_stream_velocity`
- `log10_strouhal_thickness`: `np.log10(strouhal_thickness)`
- `thickness_to_chord_ratio`: `suction_side_displacement_thickness / chord_length`
- `reynolds_proxy`: `free_stream_velocity * chord_length`

Provide `get_feature_names_out()` cleanly so feature names stay traceable.

### 3. Multi-Family Benchmark & Ablation Study (Raw vs Physics Features)
Evaluate the following diverse model families on `X_train` via 5-fold `GroupKFold` (`RMSE`, `MAE`, `R2`, with `return_train_score=True`), testing BOTH `Raw (5 features)` and `Physics (12 features)` for each family:
- Scaling-sensitive models (MUST include `StandardScaler()` inside the `Pipeline`):
  1. `Poly2_Ridge`: `PolynomialFeatures(degree=2, include_bias=False)` + `StandardScaler()` + `Ridge(alpha=10.0, random_state=42)`
  2. `SVR_RBF`: `StandardScaler()` + `SVR(kernel="rbf", C=10.0, epsilon=0.1)`
  3. `KNN`: `StandardScaler()` + `KNeighborsRegressor(n_neighbors=5, weights="distance")`
  4. `MLP`: `StandardScaler()` + `MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000, early_stopping=True, random_state=42)`
- Tree-based ensembles (no scaler needed):
  5. `RandomForest`: `RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)`
  6. `ExtraTrees`: `ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1)`
  7. `GradientBoosting`: `GradientBoostingRegressor(random_state=42)`
  8. `HistGradientBoosting`: `HistGradientBoostingRegressor(random_state=42)`
- Optionally include `XGBRegressor` / `LGBMRegressor` ONLY if already installed in the Python environment (use clean `try/except ImportError` fallback; do NOT fail if absent).

Print a clear ablation table comparing Raw vs Physics CV Val RMSE for every family and export all results (`model`, `feature_set`, `cv_train_rmse`, `cv_val_rmse`, `cv_val_rmse_std`, `cv_val_mae`, `cv_val_r2`, `overfit_gap_rmse`) to `report/tables/model_benchmark_cv.csv`.

### 4. Leakage-Free Feature Selection Check (Inside CV)
Using the best-performing tree ensemble family on the Physics feature set, run an inside-CV feature selection diagnostic (e.g., `RFECV` with `GroupKFold(n_splits=5)` passed via `groups=groups_train`, scoring `neg_root_mean_squared_error`) to verify whether pruning redundant engineered features improves or preserves out-of-group CV RMSE. Log the selected feature subset and its CV RMSE vs the full 12-feature set.

### 5. Group-Aware Hyperparameter Tuning (Top 3 Distinct Families)
Select the top 3 distinct model families (with their best feature set from Section 3) and tune each using `RandomizedSearchCV` (`n_iter=25`, `cv=GroupKFold(n_splits=5)`, `scoring="neg_root_mean_squared_error"`, `refit=True`, `random_state=42`, `n_jobs=-1`, passing `groups=groups_train` to `.fit()`):
- Include meaningful regularization hyperparameters for each family (e.g., `max_depth`, `min_samples_leaf`, `learning_rate`, `l2_regularization` / `C` / `gamma` / `alpha` depending on selected families) to actively control the bias-variance trade-off.
- Re-evaluate each tuned best estimator with `cross_validate(..., cv=GroupKFold(5), groups=groups_train, return_train_score=True)` to report exact CV Train RMSE, CV Val RMSE (± SD), CV Val MAE, CV Val R2, and Overfit Gap.
- Export tuned summary (including best params JSON/string) to `report/tables/tuned_models_cv.csv`.
- Fit the single best champion pipeline (lowest CV Val RMSE) on full `X_train, y_train` and persist it to `models/champion_pipeline.joblib` (create `models/` automatically) along with a small `models/champion_metadata.json` recording feature set, CV metrics, and best hyperparameters.

### 6. Publication-Ready Figures (saved to `report/figures/`, 300 DPI, `plt.close()` after save)
1. `07_model_comparison_raw_vs_physics.png`: Grouped horizontal bar chart comparing 5-fold GroupKFold CV Val RMSE (±1 SD) of all model families on Raw vs Physics features, with a dashed vertical reference line showing Step 2's best regularized baseline (`DecisionTree_Regularized`, 4.12 dB) and best linear baseline (`OLS_Raw`, 4.81 dB).
2. `08_tuned_models_bias_variance.png`: Grouped horizontal bar chart comparing CV Train RMSE vs CV Val RMSE (±1 SD) for the 3 tuned top models alongside Step 2's `DecisionTree_Unconstrained` and `OLS_Raw` to clearly show bias-variance progress.
3. `09_learning_curve_champion.png`: Group-aware learning curve (`sklearn.model_selection.learning_curve` with `cv=GroupKFold(n_splits=5)` and `groups=groups_train`) of the champion pipeline showing Train vs Validation RMSE (±1 SD) as training sample size increases.

### 7. Verification & Code Quality
- Decompose into clean, typed functions with concise docstrings under `if __name__ == "__main__":`.
- Run `python src/03_feature_engineering_and_modeling.py` from both the repo root and `src/` to verify exit code 0 and confirm all CSVs, joblib/json artifacts, and 3 PNG figures are generated cleanly.



---



Robin - 28/11/26 - Week 2 Comprehension Guide: Pedagogical Walkthrough of EDA, Leakage & Baseline Trade-offs

Act as a patient, pedagogical Machine Learning mentor helping me truly understand my project so I can write and orally defend my **Week 2 Deliverable (Data Preparation & Baseline)** on the NASA Airfoil Self-Noise dataset myself.

### Important Rules for How You Help Me
- **Do NOT write the report for me** and do NOT dump ready-to-paste paragraphs. Explain the concepts, the intuition behind the numbers, and what each graph actually proves so I can write the document in my own words.
- **Stay strictly in Week 2 scope:** Only discuss data understanding, EDA, anti-leakage splitting, preprocessing checks, and simple baselines. Do NOT bring up Week 3 topics (no Strouhal/Reynolds feature engineering, no hyperparameter tuning, no Random Forest / Gradient Boosting).
- **Language:** Explain everything to me in **clear, everyday French** (avoid unnecessary academic jargon), while keeping the exact English variable/model names and technical terms in parentheses so I know how to write them in my English report.
- **Ground every explanation in my actual repo:** Inspect `data/airfoil_self_noise.dat`, `src/01_eda_and_validation_setup.py`, `src/02_preprocessing_and_baseline.py`, and the generated tables/figures to reference my real numbers.

### Walk Me Through the 6 Parts of My Week 2 Document
For each of the 6 topics below, explain: **(a) the intuition in plain words**, **(b) what my exact numbers/plots prove**, and **(c) 1 typical "What-If" oral defense question** with how to answer it simply:

1. **Dataset & Anti-Leakage Structure:**
   - Why do the 1,503 rows actually come from 106 unique wind-tunnel test setups?
   - Intuitively, why would a random train/test split "cheat" (~9.6% optimistic bias), and how does `GroupShuffleSplit` (84 train setups / 22 test setups) solve this?
2. **Univariate Distributions & Outliers:**
   - What does right-skewness (`frequency = 2.14`, `suction_side_displacement_thickness = 1.70`) mean visually?
   - Why do `chord_length` and `free_stream_velocity` look like isolated vertical bars instead of smooth curves?
   - Why do we keep 100% of the outliers flagged by the `1.5 × IQR` rule instead of deleting them?
3. **Bivariate Relationships & Acoustic Spectra:**
   - Why did we run Shapiro-Wilk ($p < 0.05$) and choose **Spearman correlation** + **Mutual Information** instead of standard Pearson correlation?
   - How do I read the acoustic spectra plot (`scaled_sound_pressure_level` vs `frequency`): why is `frequency` the #1 driver even though its Spearman score is only `-0.34`, and what happens around 800–1,500 Hz?
4. **Multicollinearity & VIF:**
   - Physically, why are `angle_of_attack` and `suction_side_displacement_thickness` strongly correlated ($\rho = +0.88$)?
   - In simple words, what is **VIF** (`3.44` and `2.53`), and why does being below `5` justify keeping all 5 variables without dropping any?
5. **Feature Assessment & the `log1p` Surprise:**
   - Why did `np.log1p` fail to unskew `suction_side_displacement_thickness` (`0.0004` to `0.058 m`)?
   - Why did taking the log of `frequency` hurt linear regression (`OLS_LogScaled` worse than `OLS_Raw`)?
6. **Baseline Model Selection (`GroupKFold`):**
   - How do the 6 models illustrate the **bias-variance trade-off** (`Dummy_Mean` vs `OLS_Raw` vs `DecisionTree_Unconstrained` at `0.00 dB` train error vs `DecisionTree_Regularized` at `4.12 dB` CV)?
   - Why must we justify our baseline choice strictly using **5-fold `GroupKFold` CV** (`4.12 dB`) and treat the **Hold-Out Test RMSE** (`5.10 dB`) only as a locked sanity check?

At the end of each section, give me a **2-bullet checklist of the key ideas** I must make sure to include when I draft that section.



---



Robin - 03/12/26 - Step 4: Final Evaluation, Kriging Uncertainty, Ensembling & Interpretability

Target file: `src/04_final_evaluation_and_interpretability.py` (do not modify any existing files).
Context: Strictly follow `@PROJECT_GUIDELINES.md` and `@GEMINI.md`. Do NOT read `data/airfoil_self_noise.dat` raw into context; inspect it only through the Python script.

Task: Build a modular, deterministic (`RANDOM_SEED = 42`), pure scikit-learn/scipy final modeling, out-of-syllabus probabilistic modeling (Kriging), leakage-free ensemble learning, single hold-out test evaluation, physical interpretability, and failure-mode analysis script for the NASA Airfoil Self-Noise dataset.

### 0. Environment Stability & Reproducibility Guardrails
- At the VERY TOP of the script (before importing numpy/scipy/sklearn), set `os.environ.setdefault("OMP_NUM_THREADS", "1")`, `os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")`, and `os.environ.setdefault("MKL_NUM_THREADS", "1")` to prevent the nested-parallelism hang observed in Step 3.
- Print pinned versions of all imported core libraries (`numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `statsmodels`, `joblib`, and `shap` if installed) so `requirements.txt` can be populated accurately.

### 1. Reproducible Loading, Exact Split & Safe Champion Deserialization
- Resolve paths dynamically from `Path(__file__).resolve().parents[1]` (must run cleanly from both repo root and `src/`).
- Load `data/airfoil_self_noise.dat` with the exact 6-column schema and 106 aerodynamic configuration `groups` from Steps 1–3 (1,503 rows).
- Replicate the EXACT hold-out split: `GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)` yielding 84 train groups (1,186 rows) and 22 hold-out test groups (317 rows), asserting `set(groups_train).isdisjoint(set(groups_test))`.
- **Safe `joblib.load()` for `models/champion_pipeline.joblib`:** Dynamically load `AeroacousticFeatureEngineer` from `src/03_feature_engineering_and_modeling.py` using `importlib.util` and attach it to `sys.modules["__main__"]` before loading `models/champion_pipeline.joblib` and `models/champion_metadata.json`. Verify the loaded champion matches Step 3's 5-fold GroupKFold CV Val RMSE (`1.8382 dB` ± `0.005 dB`) on `X_train` before proceeding.
- **CRITICAL GUARDRAIL:** Keep `X_test, y_test` strictly untouched throughout Sections 2, 3, and 4. All tuning, model comparison, and ensemble weight selection MUST happen strictly on `X_train, y_train` using `GroupKFold(n_splits=5)` with `groups=groups_train`.

### 2. Smooth Non-Tree Learner Tuning on `X_train` (Diversification for Ensembling)
- In Step 3, untuned `SVR_RBF` on Physics features achieved `2.3578 dB` with an overfit gap of only `0.4587 dB` (vs `1.66 dB` for tree ensembles).
- Tune `Pipeline([("physics", AeroacousticFeatureEngineer()), ("scaler", StandardScaler()), ("model", SVR(kernel="rbf"))])` strictly on `X_train` via `RandomizedSearchCV(n_iter=30, random_state=42)` with `cv=GroupKFold(n_splits=5)`, `scoring="neg_root_mean_squared_error"`, `groups=groups_train`, searching over `C` in `[10.0, 30.0, 100.0, 300.0, 1000.0]`, `gamma` in `["scale", 0.01, 0.03, 0.05, 0.1, 0.2]`, and `epsilon` in `[0.05, 0.1, 0.2, 0.5]`.
- Re-evaluate `SVR_RBF_Tuned` via 5-fold `GroupKFold` (`return_train_score=True`) and log its best hyperparameters and CV RMSE/MAE/R2/overfit gap.

### 3. Out-of-Syllabus Probabilistic Model: Gaussian Process Regressor (Kriging)
- Implement a physics-informed Kriging surrogate inside a `Pipeline`:
  - `AeroacousticFeatureEngineer()` -> `StandardScaler()` -> `GaussianProcessRegressor`
  - Composite ARD kernel: `ConstantKernel(1.0, (1e-2, 1e3)) * Matern(length_scale=np.ones(12), length_scale_bounds=(1e-2, 1e5), nu=2.5) + WhiteKernel(noise_level=0.5, noise_level_bounds=(1e-4, 1e2))`
  - Settings: `normalize_y=True`, `alpha=1e-6`, `n_restarts_optimizer=3`, `random_state=42`.
- Evaluate `GPR_MaternARD` strictly on `X_train` via 5-fold `GroupKFold` (manual fold loop so we record CV Train RMSE, CV Val RMSE ± SD, CV Val MAE, CV Val R2, AND **CV 95% Prediction Interval Empirical Coverage** using `return_std=True`).
- Fit `GPR_MaternARD` on full `X_train, y_train` and extract its learned **ARD length scales** (12 physics features) + noise level (`WhiteKernel`) for physical sensitivity analysis (smaller length scale = stronger physical sensitivity).

### 4. Leakage-Free Heterogeneous Ensemble Learning (Strictly on `X_train`)
- Combine 4 genuinely distinct model families on the 12 Physics features:
  1. `HistGradientBoosting_Tuned`: exact best params from `models/champion_metadata.json` (`l2_regularization=0.0, learning_rate=0.08, max_bins=128, max_depth=6, max_iter=500, max_leaf_nodes=63, min_samples_leaf=5, random_state=42`).
  2. `ExtraTrees_Tuned`: exact best params from `report/tables/tuned_models_cv.csv` (`n_estimators=200, ccp_alpha=0.001, max_depth=None, max_features=1.0, min_samples_leaf=1, min_samples_split=3, random_state=42, n_jobs=1`).
  3. `SVR_RBF_Tuned`: best pipeline from Section 2.
  4. `GPR_MaternARD`: Kriging pipeline from Section 3.
- **CRITICAL ANTI-LEAKAGE & ANTI-CRASH DESIGN:** Do NOT pass a precomputed full-dataset split list into `StackingRegressor` inside `cross_validate` (which causes index mismatch errors or silent group leakage). Instead:
  - Generate strict 5-fold `GroupKFold` out-of-fold (OOF) predictions on `X_train` for all 4 base pipelines (guaranteeing 0% group overlap between base training and OOF predictions).
  - Evaluate two meta-learners strictly out-of-group using the SAME 5-fold `GroupKFold` splits on the OOF prediction matrix (meta-weights are fit on 4 folds and scored on the held-out 5th fold):
    1. `Stacking_Ridge`: `RidgeCV(alphas=np.logspace(-3, 3, 25))`
    2. `Ensemble_ConvexBlend`: non-negative convex weights (`w_i >= 0`, `sum(w_i) == 1`) minimizing RMSE via `scipy.optimize.minimize(..., method="SLSQP")`.
- Export the complete `X_train` 5-fold GroupKFold comparison (4 base models + `Stacking_Ridge` + `Ensemble_ConvexBlend`, plus learned full-train meta-weights) to `report/tables/step4_cv_comparison.csv`.
- Select the single best final model strictly by lowest `GroupKFold` CV Val RMSE on `X_train`. Fit all base models + meta-learners on full `X_train, y_train` and save the winning final predictor cleanly to `models/final_best_model.joblib`.

### 5. Single Hold-Out Test Unlock (`X_test`, 22 Unseen Airfoil Groups / 317 Rows)
- Evaluate all final candidates ONCE on untouched `X_test, y_test`: `HistGradientBoosting_Tuned`, `ExtraTrees_Tuned`, `SVR_RBF_Tuned`, `GPR_MaternARD`, `Stacking_Ridge`, and `Ensemble_ConvexBlend`.
- Reload Step 2 baseline hold-out metrics (`Dummy_Mean`, `OLS_Raw`, `DecisionTree_Regularized`, `DecisionTree_Unconstrained`) from `report/tables/baseline_results.csv` to build one unified end-to-end leaderboard.
- For every model report: `Test RMSE`, `Test MAE`, `Test R2`, `Max Abs Error (dB)`, `% RMSE reduction vs OLS_Raw`, and `% RMSE reduction vs DecisionTree_Regularized`.
- **Cluster-Bootstrap Significance Test (`n_bootstrap=2000`, `random_state=42`):** Resample over the **22 test airfoil groups** (whole aerodynamic configurations with replacement, NOT row-wise) to compute 95% confidence intervals on Test RMSE for all 6 Step 4 models, plus a paired two-sided bootstrap p-value testing whether the best final model significantly outperforms the Step 3 Champion (`HistGradientBoosting_Tuned`).
- **GPR Uncertainty Calibration on `X_test`:** Compute 68% PI empirical coverage (`±1σ`), 95% PI empirical coverage (`±1.96σ`), mean 95% PI width (dB), and Spearman correlation between `|y_test - y_pred_gpr|` and `y_std_gpr`.
- Export `report/tables/final_test_evaluation.csv` and `report/tables/gpr_uncertainty_and_ard.csv`.

### 6. Physical Interpretability & Failure Mode Analysis (On `X_test`)
- **Permutation Importance:** Compute `permutation_importance` (`n_repeats=30`, `scoring="neg_root_mean_squared_error"`, `random_state=42`) on the 5 raw inputs for the winning final model, AND on the 12 physics features for `HistGradientBoosting_Tuned` (permuting the transformed matrix before the estimator). If `shap` is installed (`try/except ImportError`), also log mean `|TreeSHAP|` values for `HistGradientBoosting_Tuned`; otherwise skip gracefully. Export to `report/tables/permutation_importance.csv`.
- **Residual Diagnostics (Winning Final Model on `X_test`):** Run Shapiro-Wilk normality test, report residual mean (bias), std, skewness, and Spearman correlation of `|residual|` vs `y_pred` and vs `frequency` (heteroscedasticity check).
- **Per-Group Failure Mode Analysis:** Compute RMSE and MAE per unseen test airfoil configuration (all 22 groups, sorted from worst to best RMSE) with `angle_of_attack`, `chord_length`, `free_stream_velocity`, `suction_side_displacement_thickness`, `n_freq_points`, `group_rmse`, `group_mae`, and `mean_signed_error`. Print the top 5 worst-predicted and top 5 best-predicted configurations and export all 22 rows to `report/tables/worst_test_configurations.csv`.

### 7. Publication-Ready Figures (saved to `report/figures/`, 300 DPI, `plt.close()` after save, no `plt.show()`)
1. `10_final_model_progression.png`: Horizontal bar chart showing Test RMSE progression across the entire project (`Dummy_Mean` -> `OLS_Raw` -> `DecisionTree_Regularized` -> `SVR_RBF_Tuned` -> `ExtraTrees_Tuned` -> `HistGradientBoosting_Tuned` -> `GPR_MaternARD` -> `Stacking_Ridge` -> `Ensemble_ConvexBlend`), with 95% cluster-bootstrap error bars on Step 4 models and direct RMSE annotations.
2. `11_gpr_uncertainty_spectra.png`: 2x2 grid of acoustic spectra (SPL in dB vs `log10(frequency)`) for 4 unseen test airfoil configurations (the 2 lowest-RMSE and 2 highest-RMSE test groups) plotting ground truth points, best final model prediction, GPR mean prediction, and shaded GPR 95% prediction interval (`±1.96σ`), titled with each group's physical parameters (`α`, `c`, `U∞`, `δ*`).
3. `12_physical_interpretability.png`: Two-panel figure — (Left) Top 10 physics feature Permutation Importance (mean ± SD RMSE increase in dB); (Right) Partial Dependence + ICE curves (`PartialDependenceDisplay` or manual PD/ICE grid) for the 2 strongest physical drivers (`log10_frequency` and `suction_side_displacement_thickness` or `strouhal_thickness`).
4. `13_final_residual_diagnostics.png`: Two-panel diagnostic plot on `X_test` for the winning final model — (Left) Actual vs Predicted SPL with `y=x` identity line and `R² / RMSE / MAE` box; (Right) Residuals vs `log10(frequency)` colored by `angle_of_attack` with `y=0` reference line to reveal regime-specific error patterns.

### 8. Verification & Code Quality
- Decompose into clean, typed functions with concise docstrings under `if __name__ == "__main__":`.
- Run `python src/04_final_evaluation_and_interpretability.py` from both repo root and `src/` to verify exit code 0, deterministic outputs, and confirm all 5 CSVs, `models/final_best_model.joblib`, and 4 PNGs are generated cleanly.



---



Robin - 05/12/26 - Week 3 Comprehension Guide: Model Development, Feature Engineering & Baseline Comparison

Act as a patient, pedagogical Machine Learning mentor helping me truly understand my project so I can write and orally defend my **Week 3 Deliverable — Model Development and Experiments** (worth 30% of the final grade, ESILV ML Course) on the **NASA Airfoil Self-Noise** dataset.

### Important Rules for How You Help Me
- **Comprehension Mode Only (Do NOT write the report for me):** Do NOT dump ready-to-paste report paragraphs. Explain the physical intuition, the statistical reasoning behind every number, and what each generated figure/table proves so I can write the English document in my own words.
- **Stay Strictly in Week 3 Scope (aligned with the grading rubric):** Focus exclusively on the 4 Week 3 evaluation criteria:
  1. **Relevance of the selected models** (including ensemble learning and an out-of-syllabus algorithm justified by a scientific reference paper),
  2. **Experimental methodology** (domain feature engineering, ablation study, `RFECV`, and leakage-free tuning inside `GroupKFold`),
  3. **Comparison with the Week 2 baseline** (`DecisionTree_Regularized` at `4.1199 dB` CV RMSE),
  4. **Analysis of results** (bias-variance diagnostics, learning curves, and physical error regimes).
  Do NOT unlock `X_test` prematurely or jump into Week 4 final presentation/synthesis tasks.
- **Language:** Explain everything to me in **clear, everyday French** (no unnecessary academic jargon), while keeping the exact English variable names, model names, and technical terms in parentheses so I know how to write them in my English report.
- **Ground every explanation in my actual repo:** Follow `@PROJECT_GUIDELINES.md` and `@GEMINI.md`. Inspect `src/03_feature_engineering_and_modeling.py` (and `src/04_final_evaluation_and_interpretability.py` only if needed to check the out-of-syllabus model setup), `ai_governance/AI_AUDIT.md`, and the CSV tables / PNG figures in `report/` to reference my exact numbers.

### Walk Me Through the 4 Pillars of My Week 3 Document
For each of the 4 sections below, explain: **(a) the intuition in plain words**, **(b) what my exact numbers and plots prove**, and **(c) 1 typical "What-If" oral defense question** with how to answer it simply:

1. **Experimental Methodology & Aeroacoustic Feature Engineering (5 Raw vs. 12 Engineered Features):**
   - How did replacing `np.log1p` with `np.log10` fix the Week 2 scaling issue on boundary-layer thickness (`suction_side_displacement_thickness`)?
   - Physically, what do the engineered aeroacoustic variables represent (`Strouhal` numbers $St_c = f \cdot c / U$ and $St_{\delta^*} = f \cdot \delta^* / U$, thickness-to-chord ratio $\delta^*/c$, and Reynolds proxy $U \cdot c$)?
   - What does the **ablation study** (comparing models trained on 5 raw features vs. 12 engineered features) and `RFECV` inside `GroupKFold(5)` prove numerically?
   - Why must all preprocessing, feature selection, and hyperparameter tuning (`RandomizedSearchCV` / `GridSearchCV`) stay strictly inside the 84 training setups (`1,186` rows) while keeping the 22 hold-out test setups (`317` rows) locked?

2. **Relevance of the Selected Model Families & Out-of-Syllabus Algorithm:**
   - Why do ensemble methods (`HistGradientBoosting`, `RandomForest`, `ExtraTrees`) and smooth kernel/neural models (`SVR_RBF`, `MLP`) overcome the two Week 2 limitations (linear underfitting and single-tree stair-step overfitting)?
   - How do we justify our **out-of-syllabus algorithm** (e.g., `GaussianProcessRegressor` / Matérn 5/2 ARD Kriging, or the non-course model in our pipeline) using a **scientific reference paper** (e.g., Rasmussen & Williams, 2006; Brooks, Pope & Marcolini, 1989), and why is it relevant for small, continuous wind-tunnel datasets?

3. **Quantitative Comparison Against the Week 2 Baseline:**
   - Walk me through the exact progression table from Week 2 `Dummy_Mean` (`6.83 dB` CV) and `OLS_Raw` (`4.81 dB` CV) and our Week 2 baseline `DecisionTree_Regularized` (`4.1199 dB` CV) down to our tuned Week 3 models (exact CV RMSE, MAE, $R^2$, train-validation gap, and % RMSE reduction).

4. **Analysis of Results & Diagnostic Curves:**
   - How do I read the champion learning curve (`09_learning_curve_champion.png`) to prove that variance decreased without data leakage?
   - Why was setting `shuffle=True` inside `learning_curve()` critical to fix the sequential block-order bias in `airfoil_self_noise.dat` (as documented in `AI_AUDIT.md`)?
   - Which aerodynamic regimes (e.g., high angles of attack / stall vs. attached flow) still generate the largest prediction errors, and why?

At the end of each section, give me a **2-bullet checklist of the key ideas** I must make sure to include when I draft my Week 3 report.