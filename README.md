# Longitudinal Welfare Dynamics, Shock Vulnerability, and Machine-Learning Social Protection Targeting in Nigeria (2010–2024)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Econometrics](https://img.shields.io/badge/Econometrics-TWFE%20%7C%20Mundlak%20CRE%20%7C%20Oaxaca--Blinder-darkgreen.svg)](#econometric--ml-methodology)
[![Data](https://img.shields.io/badge/Data-World%20Bank%20LSMS--ISA%20Nigeria%20GHS--Panel%20W1--W5-orange.svg)](#data-architecture)

An end-to-end longitudinal econometrics and machine-learning pipeline harmonizing **five waves of the Nigeria General Household Survey–Panel (GHS-Panel, 2010/11–2023/24)** (`519` raw survey files; `24,242` household-wave observations across `8,584` unique households) to identify the structural determinants of household welfare and evaluate out-of-wave Proxy Means Testing (PMT) during macroeconomic inflation shocks.

---

## Key Empirical & Policy Findings

| Analytical Dimension | Core Finding | Quantitative Evidence |
| :--- | :--- | :--- |
| **14-Year Real Welfare Trajectory** | Survey-weighted real per-capita consumption contracted steadily from 2010/11 to 2023/24, with urban households hit hardest proportionally. | National real welfare fell **-31.8%** (`₦289,743` $\rightarrow$ `₦197,653` in constant 2018 ₦); Urban fell **-35.6%** (`₦372,422` $\rightarrow$ `₦239,690`), Rural fell **-27.2%** (`₦234,590` $\rightarrow$ `₦170,689`). |
| **2023/24 Food Security Surge & Oaxaca-Blinder Decomposition** | Moderate-to-severe food insecurity (`FIES >= 4`) jumped by **+24.55 pp** between 2018/19 and 2023/24 (`32.9%` $\rightarrow$ `57.5%`), driven primarily by economy-wide macro regime shift rather than observable trait drift. | Food-price shock incidence surged fourfold (`18.5%` $\rightarrow$ `78.2%`), explaining **+3.74 pp (15.2%)** of the FIES surge; **+21.12 pp (86.0%)** stems from macroeconomic structural return/intercept shift. |
| **Within-Household Welfare & Resilience Buffers (TWFE)** | Productive assets, land tenure, credit access, and housing security buffer consumption and food adequacy within the same household over time. | A $+1\text{ SD}$ gain in durable assets raises real welfare by **+6.07%** ($p < 0.01$); owned plots raise welfare by **+4.07%** ($p < 0.05$); credit raises welfare by **+3.67%** ($p < 0.10$); dwelling ownership lowers food shortage by **3.85 pp** ($p < 0.01$). |
| **Gender & Shock Vulnerability (TWFE)** | Transitions into female headship and covariate shocks impose immediate welfare and caloric penalties. | Within-HH transition to female headship cuts real welfare by **-7.61%** ($p < 0.01$) and raises FIES by **+0.48 pts** ($p < 0.05$). Food-price and climate shocks raise 12m food shortage by **+14.97 pp** and **+11.32 pp** ($p < 0.01$). |
| **Structural Sorting & Safety-Net Targeting (Mundlak CRE)** | Cluster-robust Mundlak Wald tests reject standard Random Effects across all outcomes ($p < 10^{-8}$). | Head education raises welfare by **+7.01%/tier** ($p < 0.01$); road remoteness cuts welfare by **-2.76%** per log-km ($p < 0.01$). Safety-net recipients average **-16.82%** lower long-run welfare ($p < 0.01$), confirming pro-poor targeting. |
| **Out-of-Wave ML Targeting (`Waves 1–4` $\rightarrow$ `Wave 5`)** | Augmenting baseline PMT predictors with durable assets, tenure, credit, and geospatial features sharpens emergency targeting in the deepest deprivation tail. | At the **Top 10% budget cap**, expanded predictors raise Wave 5 precision to **80.0%–81.7%** (`+1.3` to `+1.5 pp`) for moderate/severe FIES and **48.6%–50.1%** (`+3.6` to `+3.8 pp`, `1.76x` lift) for severe FIES (`FIES >= 7`). |
| **Attrition & Weighting Robustness** | Results remain invariant across balanced 5-wave tracking (`1,352` HHs), survey weights, and Inverse Probability of Attrition Weights (IPAW). | All 13 Wave 1 baseline covariates satisfy Imbens–Wooldridge balance ($\lvert\text{Normalized Diff}\rvert \le 0.154 < 0.25$). |

---

## Repository & Pipeline Architecture

```text
Nigeria_household_survey/
├── data/
│   ├── raw/                         # World Bank LSMS-ISA GHS-Panel Waves 1–5 (519 CSVs)
│   └── processed/
│       └── ghs_panel_waves1_5_full.parquet  # Harmonized 104-column panel (24,242 obs; 8,584 HHs)
├── notebooks/
│   ├── 01_harmonize_core_panel.ipynb        # Wave 1–5 roster, consumption, welfare & demographics
│   ├── 02_harmonize_food_security.ipynb     # 12m food shortage, adult meals, FIES (W3–5) & rCSI (W1–3)
│   ├── 03_harmonize_shocks_coping.ipynb     # Food-price, climate/ag, health/death & conflict shocks
│   ├── 04_harmonize_assets_tenure.ipynb     # PCA durable asset index, dwelling & agricultural plot tenure
│   ├── 05_harmonize_credit_safetynets.ipynb # Formal/informal loans & social assistance rosters
│   ├── 06_harmonize_community_geo.ipynb     # EA infrastructure index, market/road distance & EVI/NDVI
│   ├── 07_merge_validate_panel.ipynb        # Panel integrity checks, balanced flags & unified weights
│   ├── 08_exploratory_panel_audit.ipynb     # Missingness diagnostics & distribution validation
│   ├── 09_panel_econometrics_twfe_cre.ipynb # Two-Way Fixed Effects, Mundlak CRE & Wald tests
│   ├── 10_ml_targeting_expanded.ipynb       # Leakage-free out-of-wave Wave 5 ML targeting & budget sim
│   ├── 11_structural_decomposition_figures.ipynb # Weighted trends, Oaxaca-Blinder & 300-DPI figures
│   └── 12_robustness_attrition_checks.ipynb # IPAW attrition audit, balanced/weighted TWFE & FIES >= 7
├── outputs/
│   ├── figures/                     # High-resolution PNG & vector PDF figures (fig_11_1 to fig_11_3)
│   └── tables/                      # 17 publication-ready CSV & LaTeX tables (table_09* to table_12*)
└── README.md

```

---

## Reproducibility & Environment Setup

1. **Data Source:** Download the Nigeria General Household Survey–Panel (Waves 1–5: 2010/11, 2012/13, 2015/16, 2018/19, and 2023/24) from the [World Bank Microdata Library (LSMS-ISA)](https://microdata.worldbank.org/) and place wave folders inside `data/raw/`.
2. **Environment:** Python `3.11+` with `pandas`, `numpy`, `pyarrow`, `scipy`, `statsmodels`, `scikit-learn`, and `matplotlib`.
3. **Execution:** Run notebooks `01` through `08` sequentially to build `data/processed/ghs_panel_waves1_5_full.parquet`, followed by analytical notebooks `09` through `12` to regenerate all LaTeX tables in `outputs/tables/` and figures in `outputs/figures/`.



# Measuring Deprivation When Prices Outrun Assets: Lessons from 14 Years of Nigerian Household Panel Data (2010–2024)

Between 2010 and 2024, Nigerian households endured a slow structural erosion of real purchasing power followed by an acute cost-of-living shock. Tracking **8,584 unique households across five waves of the Nigeria General Household Survey–Panel (GHS-Panel)** reveals that national survey-weighted real per-capita consumption fell by **31.8 percent** in constant 2018 Naira—dropping from **₦289,743** in 2010/11 to **₦213,927** in 2018/19 and **₦197,653** in 2023/24. Over the same span, moderate-to-severe food insecurity on the FAO Food Insecurity Experience Scale ($\text{FIES} \ge 4$) surged from **32.9 percent** in 2018/19 to **57.5 percent** in 2023/24, with **28.4 percent** of Wave 5 households experiencing severe food deprivation ($\text{FIES} \ge 7$).

For economists and social protection policymakers designing Nigeria's National Social Register (NSR) and shock-responsive cash transfer programs, these 14 years of longitudinal evidence expose a fundamental tension between **chronic structural poverty** and **acute macroeconomic shock vulnerability**.

---

#### 1. What Protects Households Within Their Own Lifecycles?

Cross-sectional snapshots often confuse where people live with what actually buffers them against hardship. By estimating **Two-Way Fixed Effects (TWFE)** and **Mundlak Correlated Random Effects (CRE)** models on the same households tracked over time—and formally rejecting standard Random Effects via cluster-robust Mundlak Wald tests ($p < 10^{-8}$)—four causal mechanisms stand out:

* **Productive Assets, Land, and Credit Smooth Consumption:** Within the same household over time, a one-standard-deviation increase in durable household assets raises real per-capita consumption by **6.07 percent** ($p < 0.01$). Acquiring or holding owned agricultural plots raises real welfare by **4.07 percent** ($p < 0.05$), accessing formal or informal credit raises real welfare by **3.67 percent** ($p < 0.10$), and dwelling ownership reduces 12-month food shortage risk by **3.85 percentage points** ($p < 0.01$).
* **Education and Agro-Ecology Anchor Long-Run Resilience:** Across households, each step up in household head education raises real per-capita welfare by **7.01 percent** ($p < 0.01$) and significantly improves every food-security metric (`-1.81 pp` food shortage, `-0.213` FIES points, and `-2.54 pp` severe hunger). Households in greener agro-ecological zones (`veg_greenness_z`) experience substantially lower food insecurity (`-3.12 pp` food shortage, `-3.48 pp` severe hunger) because own-farm food production insulates caloric intake even where cash expenditure is modest.
* **Transitions into Female Headship Trigger Sharp Welfare Losses:** Cross-sectionally, female-headed households appear **8.32 percent** wealthier than male-headed households because female headship is more common in higher-expenditure Southern states. Once fixed regional and household traits are held constant, however, **transitioning into female headship within the same household**—typically following widowhood, divorce, or spousal separation—cuts real per-capita welfare by **7.61 percent** ($p < 0.01$) and elevates food insecurity (`+0.48` FIES points, $p < 0.05$).
* **Expenditure Alone Understates Shock Distress:** Food-price shocks raise 12-month food shortage probability by **14.97 percentage points** ($p < 0.01$) and severe hunger (`FIES >= 7`) by **5.54 percentage points** ($p < 0.01$). Yet climate, health, and conflict shocks show small positive within-household coefficients on measured per-capita spending (`+3.0%` to `+6.6%`) even as meal frequency and dietary adequacy fall. Emergency medical outlays and distress market food purchases following crop failure inflate recorded expenditure while household nutrition deteriorates—proving that experiential food-security indicators must accompany consumption metrics during crises.

---

#### 2. Why 86% of the 2023/24 Food-Security Surge Was a Macro Regime Shift

Between Wave 4 (`2018/19`) and Wave 5 (`2023/24`), moderate-to-severe food insecurity jumped by **24.55 percentage points** nationwide, driven by rapid Northern catch-up (**+36.0 pp** in North Central, **+35.4 pp** in North East, **+29.2 pp** in North West) alongside acute market-price compression in the South (**71.0%** prevalence in South South and **69.9%** in South East, where real expenditure fell by nearly **20 percent**).

A weighted **Oaxaca-Blinder decomposition** reveals why traditional poverty indicators struggled to anticipate the breadth of the 2023/24 crisis:

1. **Observed Covariate Shifts Account for Only 14.0% (`+3.43 pp`) of the Surge:** Household reports of food-price shocks jumped more than fourfold from **18.5 percent** to **78.2 percent**, accounting for **+3.74 percentage points (15.2%)** of the FIES increase at pre-crisis weights, while modest expansions in credit access (`9.1%` $\rightarrow$ `15.3%`) cushioned `-0.69 pp`.
2. **Macroeconomic Structural Shift Accounts for 86.0% (`+21.12 pp`) of the Surge:** Following the May 2023 fuel-subsidy removal, Naira exchange-rate unification, and headline food inflation approaching 40 percent, the baseline relationship between household characteristics and food security shifted upward across the entire income distribution. Simultaneously, formal social safety-net coverage contracted pro-cyclically from **10.4 percent** in 2018/19 to **3.8 percent** in 2023/24.

---

#### 3. Designing Smarter Proxy Means Tests (PMT) for Both Chronic Poverty and Macro Shocks

To test how social protection programs perform when consumption cannot be directly observed, machine-learning models were trained strictly on pre-2020 survey waves (`Waves 1–4`) and evaluated out-of-sample on **Wave 5 (`2023/24`)** across realistic fiscal coverage caps (`Top 10%`, `Top 20%`, and `Top 30%`):

* **Layer Asset, Tenure, and Geospatial Predictors for Ultra-Poor Emergency Relief (`Top 10%`):** Under tight rationing (`Top 10%` coverage), enriching standard demographic-and-shock PMT models with durable assets, dwelling and plot tenure, credit access, and road/market remoteness raises targeting precision to **80.0%–81.7%** on moderate-to-severe FIES (`+1.3` to `+1.5 pp` over baseline) and **48.6%–50.1%** on severe food insecurity (`+3.6` to `+3.8 pp`, a **1.76x** improvement over random selection).
* **Use Regularized Linear Models for Broad Shock Expansion (`Top 30%`):** When expanding coverage to the **Top 30%** during a nationwide inflation shock, L2-regularized Logistic Regression (`ROC-AUC = 0.6791` on FIES; `0.6754` on food shortage) consistently outperforms Random Forest and Gradient Boosting (`0.6046`–`0.6589`). Complex tree models overfit pre-crisis regional and asset interactions that break down when inflation pushes urban and middle-tier households into food stress.
* **Pair Static PMT Scores with Dynamic Price-Shock Triggers:** Because **86.0%** of the 2023/24 food-insecurity surge stemmed from macroeconomic price shifts rather than slow-moving asset depletion, static asset-based Proxy Means Tests should be reserved for **chronic poverty identification**, while **shock-responsive cash transfers** incorporate high-frequency market-price triggers, gender-transition flags (recent widowhood/separation), and rapid recalibration of baseline eligibility thresholds.

```