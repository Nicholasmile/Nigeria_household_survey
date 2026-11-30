# Methodological & Analytical Decision Log: Nigeria GHS-Panel (2010–2024)

This document records the theoretical, econometric, and data-engineering logic behind every modeling and pipeline decision made from raw survey ingestion (`Notebook 01`) through attrition robustness checks (`Notebook 12`) across the five waves of the **Nigeria General Household Survey–Panel (GHS-Panel: 2010/11, 2012/13, 2015/16, 2018/19, and 2023/24)**.

---

## Phase 1: Longitudinal Data Engineering & Harmonization (Notebooks 01–08)

### 1.1 Panel Structure & Refreshment Sample Retention (`24,242` Obs; `8,584` Households)
* **Decision:** Retain all observed household-wave records in an unbalanced master panel (`ghs_panel_waves1_5_full.parquet`) alongside explicit longitudinal tracking flags (`is_5wave_balanced`, `waves_observed`), rather than restricting the primary sample to only the `1,352` households tracked continuously from Wave 1 to Wave 5.
* **Logic:** In Wave 4 (`2018/19`), the World Bank LSMS-ISA and National Bureau of Statistics (NBS) executed a partial panel refresh—retaining ~1,507 original Wave 1 households while adding ~3,600 fresh representative households. Dropping refreshment households would discard over **70% of Wave 4 and Wave 5 statistical power** and under-represent newly formed households. Retaining the full unbalanced panel maximizes efficiency in Two-Way Fixed Effects (which uses every household observed $\ge 2$ waves: $G = 7,385$ households) while allowing `Notebook 12` to verify invariance on the strict 5-wave balanced cohort (`N = 5,783`).

### 1.2 Real Welfare Deflation & Log Transformation (`log_real_welfare_pc`)
* **Decision:** Deflate nominal per-capita consumption expenditure into constant **2018 Naira (`real_welfare_pc_2018`)** using spatial-temporal price deflators and model its natural logarithm (`log_real_welfare_pc`).
* **Logic:** Between 2010 and 2024, Nigeria experienced cumulative multi-hundred-percent inflation and sharp regional food-price dispersion. Nominal Naira comparisons across waves or geopolitical zones are economically meaningless. Taking the natural log normalizes right-skewed consumption distributions, reduces outlier leverage, and allows regression coefficients ($\beta$) to be interpreted directly as approximate **percentage changes** ($100 \times (e^\beta - 1)$).

### 1.3 Multi-Dimensional Food Security Measurement (`food_shortage_12m`, `meals_adults_day`, `fies_raw_score`, `rcsi_score`)
* **Decision:** Harmonize four complementary food-security indicators across their exact valid wave windows rather than forcing a single synthetic index across all five waves:
  * **12-Month Food Shortage (`food_shortage_12m`) & Adult Meal Frequency (`meals_adults_day`):** Waves 1–5 (full 14-year arc).
  * **Food Insecurity Experience Scale (`fies_raw_score`, $0\text{–}8$ scale):** Waves 3–5 (`2015/16–2023/24`), discretized at standard FAO thresholds for Moderate-to-Severe ($\text{FIES} \ge 4$) and Severe ($\text{FIES} \ge 7$) food insecurity.
  * **Reduced Coping Strategies Index (`rcsi_score`):** Waves 1–3 (`2010/11–2015/16`).
* **Logic:** Survey instruments evolved across LSMS-ISA rounds (rCSI was phased out after Wave 3 as the FAO FIES module was introduced in Wave 3). Modeling each indicator on its native, un-imputed wave support avoids artificial cross-instrument imputation bias while allowing us to verify whether structural determinants hold across both short-term dietary coping (`rCSI`) and experiential hunger (`FIES`).

### 1.4 Cross-Wave Harmonization of Assets, Tenure, Amenities & Education
* **Decision 1 — Within-Wave Standardized Asset Index (`asset_index_z`):** Construct a Principal Component Analysis (PCA) wealth index from durable household goods and standardize it ($z$-score) within each wave.
  * *Logic:* Item lists in household asset rosters expand across decades (e.g., smartphones and modern appliances appear in later waves). Within-wave standardization preserves a consistent relative wealth ranking without conflating questionnaire expansion with real asset accumulation.
* **Decision 2 — Agricultural Plot Ownership (`plot_any_owned_all`):** Code non-cultivating households as `0` rather than missing (`NaN`) when constructing `plot_any_owned_all`.
  * *Logic:* In agricultural modules (`sect11b`), plot-tenure questions are skipped for non-farming households. Leaving non-farmers as `NaN` would silently drop all urban and non-agricultural households from the panel regressions via listwise deletion. Coding `0` preserves the full national sample while `ag_cultivator` separately controls for active farming status.
* **Decision 3 — Forward-Only Education Imputation (`head_edu_past` vs. `head_edu_tier_hh`):** Use household-maximum attainment (`head_edu_tier_hh`) as a time-invariant structural control ($Z_i$) in Mundlak CRE, but use strictly forward-filled (`ffill`) education (`head_edu_past`) in ML targeting.
  * *Logic:* Adult educational attainment is largely fixed, so household maximums capture long-run human capital in structural regressions. In predictive ML (`Notebook 10`), however, backfilling Wave 5 values into Waves 1–4 would introduce **temporal data leakage**, so only past-or-current wave values (`ffill`) are permitted.
* **Decision 4 — Community Infrastructure Scale Shift (`comm_amenity_norm_ea`):** Flag the Wave 5 shift from binary physical infrastructure availability (Waves 1–4) to subjective 5-point community trend ratings (Wave 5).
  * *Logic:* Documenting this instrument break prevents misinterpreting the negative within-EA coefficient in TWFE as physical infrastructure destruction, while allowing the cross-EA Mundlak household time-mean (`comm_amenity_norm_ea_bar`) to cleanly capture long-run spatial infrastructure disparities.

---

## Phase 2: Panel Econometric Identification (Notebook 09)

### 2.1 Dual Estimator Strategy: Two-Way Fixed Effects (TWFE) + Mundlak Correlated Random Effects (CRE)
* **Decision:** Estimate both **TWFE** ($y_{it} = \alpha_i + \lambda_t + X_{it}'\beta + \varepsilon_{it}$) and **Mundlak CRE** ($y_{it} = \mu + X_{it}'\beta + \bar{X}_i'\gamma + Z_i'\delta + \lambda_t + u_{it}$) with standard errors clustered at the household level (`hhid`) and exact finite-sample degrees-of-freedom adjustments matching Stata's `xtreg, fe vce(cluster hhid)`.
* **Logic:**
  1. **Why TWFE alone is insufficient:** TWFE eliminates all unobserved household fixed effects ($\alpha_i$) and nationwide macro shocks ($\lambda_t$), isolating causal within-household changes ($\beta$). However, it absorbs and wipes out critical policy variables that rarely change within a household—such as head education, road remoteness, market distance, and agro-ecological greenness ($Z_i$).
  2. **Why standard Random Effects is invalid:** Standard RE assumes unobserved household ability/wealth is uncorrelated with covariates ($\text{Cov}(\alpha_i, X_{it}) = 0$). Our cluster-robust **Mundlak Joint Wald Tests ($H_0: \gamma = 0$)** reject standard RE at $p < 10^{-8}$ across all five outcomes ($\chi^2(16) = 855.07, p = 1.11 \times 10^{-171}$ for log real welfare).
  3. **How Mundlak CRE solves both:** Adding household time-means ($\bar{X}_i$) explicitly models $\alpha_i = \bar{X}_i'\gamma + \eta_i$. This recovers the exact within-household $\beta$ estimates while allowing us to estimate structural $Z_i$ parameters ($\delta$) and diagnose **selection paradoxes** ($\gamma$)—such as proving that safety nets appear positively correlated with food shortage only because programs target chronically poorer households (`-16.82%` long-run welfare on `snet_any_received_bar`), and resolving the cross-sectional (`+8.32%` welfare) vs. longitudinal (`-7.61%` welfare) female-headship paradox.

---

## Phase 3: Out-of-Wave Machine Learning Targeting (Notebook 10)

### 3.1 Strict Temporal Validation (`Waves 1–4` Train $\rightarrow$ `Wave 5` Test)
* **Decision:** Train all classifiers exclusively on pre-2020 survey rounds (`Waves 1–4` for food shortage; `Waves 3–4` for FIES) and evaluate strictly out-of-sample on **Wave 5 (`2023/24`)**, rather than using random $k$-fold cross-validation across pooled waves.
* **Logic:** Random $k$-fold CV leaks future macroeconomic regimes into training folds and places the same household in both train and test sets, yielding artificially inflated accuracy. In real-world social protection deployment, policymakers calibrate a Proxy Means Test (PMT) using historical survey waves and apply those weights forward into an unseen crisis year. Temporal splitting directly stress-tests model resilience under Nigeria's 2023/24 inflation shock.

### 3.2 Nested Feature Comparison (`Baseline 12` vs. `Expanded 21`)
* **Decision:** Benchmark a parsimonious **Baseline (12 features)** (demographics, farming, shocks, zone) against an **Expanded (21 features)** specification adding 9 asset, tenure, credit, safety-net, community, and geospatial covariates, strictly excluding consumption expenditure and all food-security sub-items.
* **Logic:** Because consumption expenditure is expensive and slow to collect in national registries, PMT models must rely on observable proxy indicators. Comparing nested sets isolates the exact marginal predictive value of adding asset indices, land/dwelling tenure, financial inclusion, and satellite/GIS variables (`log_dist_market`, `log_dist_road`, `veg_greenness_z`).

### 3.3 Policy Budget Cutoffs (`Top 10%`, `Top 20%`, `Top 30%`) & `PR-AUC` Over Fixed `0.50` Thresholds
* **Decision:** Evaluate models using `ROC-AUC`, `PR-AUC`, and **Precision@K / Recall@K** at **10%, 20%, and 30%** population coverage caps rather than default `0.50` probability accuracy.
* **Logic:**
  1. **Base-Rate Shift:** Moderate-to-severe FIES prevalence surged from `34.8%` (Waves 3–4) to `58.2%` (Wave 5). Any fixed `0.50` probability threshold calibrated on pre-crisis base rates misclassifies the shifted distribution.
  2. **Fiscal Rationing Realism:** Social safety nets (such as Nigeria's NASSP) operate under fixed budget caps rather than covering the entire population. Top `10%` (ultra-poor emergency relief), `20%` (standard targeted PMT), and `30%` (broad shock-response expansion) evaluate accuracy strictly inside actionable budget windows.
  3. **Why Regularized Linear Models Beat Trees Under Regime Shifts:** L2-regularized Logistic Regression (`ROC-AUC = 0.6791`) outperformed Random Forest (`0.6575`) and Gradient Boosting (`0.6589`) because tree ensembles overfit pre-2020 regional/asset interactions that broke down during the 2023/24 inflation surge, whereas expanded asset/geospatial features sharpened deep-tail precision (`80.0%–81.7%` at Top `10%`).

---

## Phase 4: Macro-Regional Decomposition & Robustness Audits (Notebooks 11–12)

### 4.1 Survey-Weighted Trends & Two-Fold Oaxaca-Blinder Decomposition (`Notebook 11`)
* **Decision:** Apply unified cross-sectional weights (`wt_cross_unified`) for population-representative trends (`2010–2024`) and run a two-fold weighted **Oaxaca-Blinder decomposition** of the Wave 4 $\rightarrow$ Wave 5 FIES surge (`+24.55 pp`) anchored at pre-crisis Wave 4 returns ($\hat{\beta}_{W4}$).
* **Logic:** Unweighted panel averages over-represent smaller states due to equal-allocation sampling per state in the GHS-Panel design. Applying `wt_cross_unified` recovers true national and zonal prevalence rates. Anchoring the Oaxaca-Blinder decomposition at $\hat{\beta}_{W4}$ cleanly answers a vital policy question: *How much of the 2023/24 hunger surge came from observable household shocks (`14.0%`, led by food-price shocks at `15.2%`), versus an economy-wide macroeconomic regime shift (`86.0%`) following subsidy removal and currency unification?*

### 4.2 Referee-Proofing Sensitivity Checks (`Notebook 12`)
* **Decision:** Execute four targeted robustness checks:
  1. **Imbens–Wooldridge Attrition Balance & Stabilized IPAW:** Verify whether Wave 1 households tracked to Wave 5 (`27.8%`) differ systematically from attritors and re-estimate TWFE with Inverse Probability of Attrition Weights (`ipaw_stabilized`). *Result:* All 13 Wave 1 covariates satisfy balance ($\lvert\text{Normalized Diff}\rvert \le 0.154 < 0.25$), and IPAW-TWFE coefficients match baseline estimates to within $0.002$.
  2. **Strict 5-Wave Balanced Cohort (`N = 5,783`):** Confirm that results are not driven by the Wave 4 refreshment sample composition.
  3. **Survey-Weighted TWFE (`wt_cross_unified`):** Confirm that within-household causal estimates hold when weighted to national population totals.
  4. **Severe Food Insecurity Threshold (`FIES >= 7`):** Verify that shock vulnerability and Top `10%` ML targeting gains (`+3.6` to `+3.8 pp` precision lift; `1.76x` lift over random allocation) persist at the most extreme deprivation cutoff.