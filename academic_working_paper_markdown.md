# Welfare Dynamics, Macroeconomic Regime Shifts, and Machine-Learning Social Protection Targeting in Nigeria (2010–2024)

**Author:** Kolade Malik Ishola  
**Date:** November 2026  
**JEL Classification:** I32, I38, O12, O55, C53, Q18  
**Keywords:** Longitudinal Welfare, Food Security, Proxy Means Testing, Machine Learning, Oaxaca-Blinder Decomposition, Nigeria GHS-Panel  

---

## Abstract

This study investigates the longitudinal determinants of household welfare, shock vulnerability, and out-of-wave social protection targeting across fourteen years of rapid macroeconomic change in Nigeria. Harmonizing five waves of the World Bank LSMS-ISA Nigeria General Household Survey–Panel (GHS-Panel, 2010/11–2023/24; 24,242 household-wave observations across 8,584 unique households), we combine Two-Way Fixed Effects (TWFE), Mundlak Correlated Random Effects (CRE), weighted Oaxaca-Blinder decompositions, and temporal machine-learning (ML) Proxy Means Testing (PMT). Survey-weighted real per-capita expenditure fell by **31.8 percent** between 2010/11 and 2023/24, while moderate-to-severe food insecurity on the Food Insecurity Experience Scale ($\text{FIES} \ge 4$) surged by **24.55 percentage points** between 2018/19 and 2023/24 (from 32.9 percent to 57.5 percent). Cluster-robust Mundlak joint Wald tests overwhelmingly reject standard Random Effects across all outcomes ($p < 10^{-8}$). Within households over time, durable asset accumulation (+6.07 percent real welfare per standard deviation), owned agricultural land (+4.07 percent), credit access (+3.67 percent), and dwelling ownership (-3.85 percentage points in 12-month food shortage) buffer living standards, whereas transitions into female headship (-7.61 percent welfare) and covariate shocks severely degrade food security. A weighted Oaxaca-Blinder decomposition reveals that only **14.0 percent** (+3.43 percentage points) of the 2023/24 food-insecurity surge is explained by observable covariate shifts—led by a fourfold spike in food-price shocks (+3.74 percentage points)—while **86.0 percent** (+21.12 percentage points) reflects an economy-wide macroeconomic regime shift. Finally, evaluating pre-2020 ML classifiers out-of-wave on 2023/24 households shows that enriching standard demographic PMT models with asset, tenure, credit, and geospatial indicators raises Top-10-percent emergency targeting precision to **80.0–81.7 percent** for moderate-to-severe hunger and **48.6–50.1 percent** for severe hunger ($\text{FIES} \ge 7$), whereas regularized linear models outperform tree ensembles when expanding coverage under macroeconomic covariate shift.

---

## 1. Introduction

Designing effective social protection systems in developing economies requires solving two distinct identification problems: separating chronic structural poverty from transitory shock vulnerability, and predicting household deprivation out-of-sample when direct consumption measurement is prohibitively costly. In Nigeria—Africa's most populous nation—these challenges became acute between 2010 and 2024 as households navigated commodity price cycles, regional insecurity, and the sweeping macroeconomic reforms of mid-2023, including fuel-subsidy removal, exchange-rate unification, and headline food inflation approaching 40 percent.

Existing empirical studies of Nigerian household welfare rely predominantly on cross-sectional snapshots or short two-wave panels. Cross-sectional regressions conflate causal household resilience mechanisms with unobserved spatial and household heterogeneity, while static Proxy Means Tests (PMTs) calibrated during periods of relative price stability risk substantial targeting errors when macroeconomic shocks compress purchasing power across previously food-secure strata.

This paper addresses both gaps by constructing a harmonized, 14-year longitudinal panel spanning all five waves of the Nigeria General Household Survey–Panel (GHS-Panel: 2010/11, 2012/13, 2015/16, 2018/19, and 2023/24). Consolidating 519 raw survey files into a unified dataset of **24,242 household-wave records across 8,584 unique households**, we make four contributions to the development economics and machine-learning targeting literature:

1. **Long-Run Welfare and Food-Security Accounting:** Using unified cross-sectional sampling weights, we document a **31.8 percent** cumulative decline in real per-capita consumption (constant 2018 Naira) from 2010/11 to 2023/24, accompanied by urban–rural convergence in 12-month food shortage (35.8 percent in both sectors in 2023/24) and a **24.55 percentage point** jump in moderate-to-severe FIES prevalence between 2018/19 and 2023/24.
2. **Causal Within-Household Dynamics vs. Structural Sorting:** Pairing Two-Way Fixed Effects (TWFE) with Mundlak Correlated Random Effects (CRE), we separate time-varying within-household shocks and asset accumulation from time-invariant human-capital and geospatial determinants ($Z_i$) and between-household selection terms ($\bar{X}_i$). We resolve two prominent empirical puzzles: why social safety-net receipt correlates positively with food shortage in naive regressions (pro-poor targeting toward households with 16.82 percent lower long-run welfare), and why cross-sectional female headship appears wealthier (+8.32 percent) even though transitioning into female headship within a household cuts real welfare by 7.61 percent.
3. **Macroeconomic Decomposition of the 2023/24 Hunger Surge:** Through a weighted two-fold Oaxaca-Blinder decomposition, we demonstrate that **86.0 percent** (+21.12 percentage points) of the 2018/19–2023/24 surge in moderate-to-severe food insecurity originated from a structural macroeconomic regime and return shift, whereas observable household shocks accounted for **14.0 percent** (+3.43 percentage points).
4. **Out-of-Wave Machine-Learning PMT Stress-Testing:** Training classifiers strictly on pre-2020 waves and evaluating out-of-wave on 2023/24 households across realistic fiscal budget caps (Top 10%, 20%, and 30%), we prove that augmenting demographic PMT models with durable assets, tenure, credit, and geospatial features sharpens precision in the deepest deprivation tail (Top 10%), while L2-regularized Logistic Regression outperforms tree ensembles under macroeconomic covariate shift.

---

## 2. Data and Longitudinal Harmonization (2010–2024)

### 2.1 Survey Architecture and Sample Construction

The Nigeria GHS-Panel is implemented by the National Bureau of Statistics (NBS) in collaboration with the World Bank Living Standards Measurement Study–Integrated Surveys on Agriculture (LSMS-ISA). Each wave collects multi-topic household, agricultural, community, and geospatial data across post-planting and post-harvest visits, representative at the national, urban/rural, and six geopolitical zone levels.

We harmonize all five available panel waves: Wave 1 (2010/11; $N = 5,000$ households), Wave 2 (2012/13; $N = 4,854$), Wave 3 (2015/16; $N = 4,592$), Wave 4 (2018/19; $N = 5,025$), and Wave 5 (2023/24; $N = 4,771$), yielding **24,242 household-wave observations across 8,584 unique households**. In Wave 4, the survey underwent a partial sample refresh that retained approximately 1,507 original Wave 1 households alongside roughly 3,600 newly sampled refreshment households. Retaining the full unbalanced panel maximizes estimation efficiency across all multi-wave households ($G = 7,385$ households observed at least twice), while explicit longitudinal tracking indicators allow direct verification on the strict 5-wave balanced cohort ($1,352$ households; $6,760$ household-wave rows).

### 2.2 Variable Harmonization Across Survey Rounds

* **Real Per-Capita Welfare (`log_real_welfare_pc`):** Nominal annual per-capita household consumption expenditure is deflated into constant 2018 Naira (`real_welfare_pc_2018`) using spatial-temporal price deflators and transformed via natural logarithms.
* **Multi-Dimensional Food Security:** Four indicators are modeled on their native wave windows: (i) 12-month food shortage incidence (`food_shortage_12m`, Waves 1–5), (ii) daily adult meal frequency (`meals_adults_day`, Waves 1–5), (iii) the 8-item FAO Food Insecurity Experience Scale (`fies_raw_score`, Waves 3–5), discretized at standard cutoffs for moderate-to-severe ($\text{FIES} \ge 4$) and severe ($\text{FIES} \ge 7$) food insecurity, and (iv) the Reduced Coping Strategies Index (`rcsi_score`, Waves 1–3).
* **Durable Assets and Property Tenure:** We compute a Principal Component Analysis (PCA) wealth score from durable goods standardized within each wave (`asset_index_z`). Housing tenure is captured by dwelling ownership (`dwelling_owned`), while agricultural land tenure (`plot_any_owned_all`) codes non-cultivating households as zero alongside an active cultivation indicator (`ag_cultivator`).
* **Shocks, Credit, Safety Nets, and Geospatial Controls:** Household shock indicators harmonize post-planting and post-harvest reports into food-price shocks, climate/agricultural shocks, health/mortality shocks, and theft/conflict shocks. Financial inclusion (`credit_any_loan`) and social assistance (`snet_any_received`) record formal or informal loan uptake and safety-net transfers. Geospatial covariates incorporate log distance to the nearest major market (`log_dist_market`), log distance to an all-season road (`log_dist_road`), and standardized satellite vegetation greenness (`veg_greenness_z`; EVI/NDVI).

### Table 1: Survey-Weighted National and Sectoral Trends in Nigeria (2010/11–2023/24)

| Indicator (Survey-Weighted Mean) | W1 (10/11) | W2 (12/13) | W3 (15/16) | W4 (18/19) | W5 (23/24) | Change (W1–W5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Real Welfare Per Capita (2018 ₦)** | ₦289,743 | ₦261,707 | ₦265,876 | ₦213,927 | ₦197,653 | **-31.8%** |
| — Urban Real Welfare (2018 ₦) | ₦372,422 | ₦315,192 | ₦342,240 | ₦277,448 | ₦239,690 | **-35.6%** |
| — Rural Real Welfare (2018 ₦) | ₦234,590 | ₦226,116 | ₦212,934 | ₦184,799 | ₦170,689 | **-27.2%** |
| **12-Month Food Shortage (%)** | 19.7% | 19.8% | 19.6% | 31.6% | 35.8% | **+16.1 pp** |
| — Urban Food Shortage (%) | 24.9% | 23.1% | 23.5% | 32.5% | 35.8% | **+10.9 pp** |
| — Rural Food Shortage (%) | 16.2% | 17.6% | 17.0% | 31.2% | 35.8% | **+19.6 pp** |
| **FIES Mod/Severe ($\ge 4$, %)** | — | — | 37.0% | 32.9% | 57.5% | **+20.5 pp** *(W3–W5)* |
| **Food-Price Shock Exposure (%)** | 5.8% | 6.5% | 12.4% | 18.5% | 78.2% | **+72.4 pp** |
| **Climate / Ag Shock Exposure (%)** | 8.5% | 10.6% | 6.8% | 13.8% | 23.1% | **+14.6 pp** |
| **Any Loan / Credit Access (%)** | 2.4% | 1.9% | 2.1% | 9.1% | 15.3% | **+12.9 pp** |
| **Social Safety-Net Receipt (%)** | 1.5% | 3.0% | 2.4% | 10.4% | 3.8% | **+2.3 pp** *(-6.6 pp W4–W5)* |

---

## 3. Panel Econometric Strategy and Results

### 3.1 Identification Framework: TWFE and Mundlak CRE

To separate within-household dynamic responses from time-invariant structural heterogeneity, we estimate two complementary panel estimators on households observed across at least two survey waves:

$$y_{it} = \alpha_i + \lambda_t + X_{it}'\beta + \varepsilon_{it}$$

$$y_{it} = \mu + X_{it}'\beta + \bar{X}_i'\gamma + Z_i'\delta + \lambda_t + u_{it}$$

In the Two-Way Fixed Effects (TWFE) specification, household fixed effects $\alpha_i$ absorb all time-invariant observed and unobserved household traits, while wave fixed effects $\lambda_t$ absorb nationwide inflation, exchange-rate regimes, and survey-mode shifts. Standard errors are clustered at the household level (`hhid`) with exact finite-sample degrees-of-freedom adjustments.

Because TWFE absorbs time-invariant spatial and human-capital determinants ($Z_i$), we simultaneously estimate the Mundlak Correlated Random Effects (CRE) specification, augmenting the model with household-level time averages $\bar{X}_i = T_i^{-1}\sum_t X_{it}$. Modeling $\alpha_i = \bar{X}_i'\gamma + \eta_i$ yields consistent within-household estimates ($\beta$), recovers coefficients on time-invariant covariates ($Z_i$), and provides a direct cluster-robust joint Wald test of $H_0: \gamma = 0$ against standard Random Effects.

### Table 2: Specification Diagnostics — Cluster-Robust Mundlak Joint Wald Tests ($H_0: \gamma = 0$)

| Outcome Variable | Wave Span | Obs ($N$) | HHs ($G$) | Wald $\chi^2(16)$ | $p$-Value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Log Real Per-Capita Welfare | W1–W5 | 19,770 | 7,385 | 855.07 | $1.11 \times 10^{-171}$ |
| 12-Month Food Shortage | W1–W5 | 19,767 | 7,386 | 73.24 | $2.68 \times 10^{-9}$ |
| Adult Meals per Day | W1–W5 | 19,721 | 7,384 | 78.90 | $2.63 \times 10^{-10}$ |
| FIES Raw Score (0–8) | W3–W5 | 9,951 | 4,389 | 203.29 | $1.72 \times 10^{-34}$ |
| Reduced Coping Index (rCSI) | W1–W3 | 11,022 | 4,253 | 137.14 | $2.61 \times 10^{-21}$ |

### 3.2 Within-Household Dynamic Estimates (TWFE)

### Table 3: Two-Way Fixed Effects (TWFE) Within-Household Estimates Across Welfare Outcomes

| Within-HH Regressor | Log Real Welfare | Food Shortage 12m | Adult Meals/Day | FIES Score (0–8) | rCSI Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Durable Asset Index ($z$) | $+0.0607^{***}$ (0.0056) | $-0.0088^{*}$ (0.0051) | $+0.0091$ (0.0067) | $-0.0445$ (0.0448) | $-0.1455$ (0.0977) |
| Dwelling Owned | $-0.0001$ (0.0148) | $-0.0385^{***}$ (0.0140) | $+0.0004$ (0.0185) | $+0.1046$ (0.1235) | $-0.2286$ (0.2816) |
| Owned Ag Plot (All HHs) | $+0.0407^{**}$ (0.0177) | $-0.0049$ (0.0166) | $-0.0168$ (0.0222) | $-0.1563$ (0.1356) | $-0.0885$ (0.3176) |
| Credit / Any Loan Access | $+0.0367^{*}$ (0.0189) | $+0.0154$ (0.0204) | $+0.0003$ (0.0218) | $+0.0102$ (0.1333) | $+0.3400$ (0.5944) |
| Safety-Net Receipt | $+0.0238$ (0.0227) | $+0.0484^{*}$ (0.0258) | $-0.0202$ (0.0250) | $-0.1816$ (0.1597) | $+0.2449$ (0.6423) |
| Agricultural Cultivator | $-0.0329$ (0.0206) | $+0.0098$ (0.0198) | $+0.0821^{***}$ (0.0234) | $+0.0012$ (0.1501) | $-0.7670^{*}$ (0.4202) |
| Household Size | $-0.0904^{***}$ (0.0036) | $+0.0070^{**}$ (0.0030) | $-0.0031$ (0.0040) | $+0.1018^{***}$ (0.0257) | $+0.1852^{***}$ (0.0680) |
| Dependency Ratio | $-0.0594^{***}$ (0.0080) | $+0.0023$ (0.0075) | $+0.0063$ (0.0092) | $-0.0020$ (0.0620) | $+0.1380$ (0.1517) |
| Female Headship | $-0.0761^{***}$ (0.0257) | $+0.0281$ (0.0255) | $+0.0094$ (0.0315) | $+0.4783^{**}$ (0.2188) | $+1.1771^{**}$ (0.5295) |
| Shock: Food Price | $-0.0046$ (0.0146) | $+0.1497^{***}$ (0.0144) | $-0.0368^{**}$ (0.0169) | $+0.8271^{***}$ (0.1214) | $+0.7741^{***}$ (0.2870) |
| Shock: Climate / Ag | $+0.0570^{***}$ (0.0151) | $+0.1132^{***}$ (0.0150) | $-0.0175$ (0.0180) | $+0.6263^{***}$ (0.1218) | $+1.3510^{***}$ (0.2774) |
| Shock: Health / Death | $+0.0293^{*}$ (0.0150) | $+0.0848^{***}$ (0.0149) | $-0.0378^{**}$ (0.0185) | $+0.3849^{***}$ (0.1180) | $+0.4112$ (0.2683) |
| Shock: Theft / Conflict | $+0.0661^{***}$ (0.0185) | $+0.0678^{***}$ (0.0195) | $-0.0751^{***}$ (0.0241) | $+0.4258^{***}$ (0.1566) | $+0.5204$ (0.3712) |
| **Observations ($N$)** | **19,770** | **19,767** | **19,721** | **9,951** | **11,022** |
| **Households ($G$)** | **7,385** | **7,386** | **7,384** | **4,389** | **4,253** |
| **Within $R^2$** | **0.1781** | **0.0617** | **0.0195** | **0.2383** | **0.0258** |

*Notes: Household-clustered standard errors in parentheses. $^{***}p<0.01$, $^{**}p<0.05$, $^{*}p<0.10$.*

### 3.3 Structural Determinants and Selection Mechanisms (Mundlak CRE)

* **Human Capital, Road Remoteness, and Agro-Ecology ($Z_i$):** Each additional tier of household head education raises real per-capita welfare by $+7.01$ log points ($p < 0.01$), lowers 12-month food shortage by 1.81 percentage points ($p < 0.01$), increases adult meals by $+0.029$ meals/day ($p < 0.01$), and reduces both FIES ($-0.213$, $p < 0.01$) and rCSI ($-0.197$, $p < 0.01$). Greater log distance to an all-season road reduces real welfare by $-2.76$ log points ($p < 0.01$). Households in greener agro-ecological zones (`veg_greenness_z`) and those further from urban markets (`log_dist_market`) experience lower food insecurity ($-3.12\text{ pp}$ and $-1.92\text{ pp}$ food shortage; $-0.262$ and $-0.133$ FIES; all $p < 0.01$), reflecting own-farm production buffers.
* **Resolving Selection Paradoxes via Household Time-Means ($\bar{X}_i$):** Safety-net recipients average $-16.82$ log points lower long-run welfare ($p < 0.01$) and $+0.536$ points higher chronic FIES ($p < 0.05$), confirming pro-poor program targeting. Cross-sectional female headship carries a $+8.32$ log-point welfare premium ($p < 0.01$) due to concentration in wealthier Southern zones, contrasting sharply with the $-7.61$ log-point welfare loss when a household transitions into female headship.

---

## 4. Regional Convergence and Oaxaca-Blinder Decomposition (2018/19–2023/24)

### Table 4: Geopolitical Zone Comparison and Oaxaca-Blinder Decomposition of the Wave 4–Wave 5 FIES Surge

| Geopolitical Zone | W4 Welfare (2018 ₦) | W5 Welfare (2018 ₦) | Welfare $\Delta\%$ | W4 FIES Mod/Sev | W5 FIES Mod/Sev | FIES $\Delta\text{pp}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| North Central | ₦185,560 | ₦171,496 | -7.6% | 10.4% | 46.4% | **+36.0 pp** |
| North East | ₦117,813 | ₦107,191 | -9.0% | 27.8% | 63.2% | **+35.4 pp** |
| North West | ₦159,235 | ₦135,016 | -15.2% | 16.7% | 45.9% | **+29.2 pp** |
| South East | ₦256,044 | ₦205,214 | **-19.9%** | 53.4% | 69.9% | +16.5 pp |
| South South | ₦247,157 | ₦271,260 | +9.8% | 53.2% | **71.0%** | +17.8 pp |
| South West | ₦299,881 | ₦240,973 | **-19.6%** | 38.2% | 53.7% | +15.5 pp |

| Oaxaca-Blinder Decomposition Component ($\bar{Y}_{W5} - \bar{Y}_{W4}$) | Contribution (pp) | Share of Surge (%) |
| :--- | :---: | :---: |
| Explained: Food-Price Shock Surge (18.5% $\rightarrow$ 78.2%) | +3.74 pp | 15.2% |
| Explained: Climate, Health & Conflict Shocks | +0.51 pp | 2.1% |
| Explained: Safety-Net Contraction & Credit Shift | -0.69 pp | -2.8% |
| Explained: Assets, Dwelling & Plot Tenure | -0.55 pp | -2.3% |
| Explained: Demographics, Education & Geography | +0.41 pp | 1.7% |
| **Subtotal: Observed Covariate Shifts ($\Delta \bar{X}'\hat{\beta}_{W4}$)** | **+3.43 pp** | **14.0%** |
| **Macro Regime / Unexplained Return Shift ($\bar{X}_{W5}'\Delta\hat{\beta} + \Delta\hat{\alpha}$)** | **+21.12 pp** | **86.0%** |
| **Total Wave 4 $\rightarrow$ Wave 5 Moderate/Severe FIES Surge** | **+24.55 pp** | **100.0%** |

---

## 5. Out-of-Wave Machine-Learning Social Protection Targeting

### Table 5: Out-of-Wave Wave 5 (2023/24) ML Targeting Performance and Budget Simulation

| Target & Model | Features | ROC-AUC | PR-AUC | Top 10% Prec. | Top 20% Prec. | Top 30% Prec. | Top 10% Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FIES Mod/Severe ($\ge 4$; W5 Base = 58.2%)** | | | | | | | |
| Logistic Regression | Baseline (12) | 0.6791 | 0.7236 | 78.6% | 77.1% | 75.5% | 1.35x |
| Logistic Regression | Expanded (21) | 0.6724 | 0.7264 | **80.0%** | **78.0%** | 75.3% | 1.38x |
| Random Forest | Baseline (12) | 0.6575 | 0.7198 | 80.5% | 78.9% | 75.1% | 1.38x |
| Random Forest | Expanded (21) | 0.6516 | 0.7238 | **81.7%** | **79.1%** | 73.9% | **1.41x** |
| Gradient Boosting | Baseline (12) | 0.6589 | 0.7259 | 79.4% | 78.2% | 75.0% | 1.36x |
| Gradient Boosting | Expanded (21) | 0.6494 | 0.7146 | 79.8% | 77.6% | 74.1% | 1.37x |
| **12-Month Food Shortage (W5 Base = 38.7%)** | | | | | | | |
| Logistic Regression | Baseline (12) | 0.6754 | 0.5222 | 58.2% | 56.0% | 55.7% | 1.50x |
| Logistic Regression | Expanded (21) | 0.6657 | 0.5136 | 57.5% | 56.1% | 54.7% | 1.49x |
| Random Forest | Baseline (12) | 0.6309 | 0.4738 | 49.7% | 49.5% | 48.6% | 1.28x |
| Random Forest | Expanded (21) | 0.6123 | 0.4590 | 46.1% | 48.6% | 47.7% | 1.19x |

---

## 6. Attrition, Weighting, and Severe Food Insecurity Robustness

1. **Imbens–Wooldridge Attrition Audit & Stabilized IPAW:** All 13 Wave 1 covariates satisfy balance between households tracked continuously to Wave 5 ($1,389$ of $5,000$; 27.8\%) and attritors ($\lvert\text{Normalized Diff}\rvert \le 0.154 < 0.25$). Stabilized IPAW-TWFE estimates match baseline estimates to within $0.002$ ($+0.0605^{***}$ on durable assets; $-0.0798^{***}$ on female headship).
2. **Strict 5-Wave Balanced Panel ($N = 5,783$) & Survey-Weighted TWFE:** Core welfare determinants and shock multipliers remain invariant across both the balanced 5-wave cohort ($+0.0642^{***}$ assets; $-0.0788^{**}$ female headship) and survey-weighted TWFE ($+0.0663^{***}$ assets; $-0.0827^{***}$ female headship).
3. **Severe Food Insecurity ($\text{FIES} \ge 7$; Wave 5 Base Rate = 28.4%):** Climate/agricultural shocks ($+8.32\text{ pp}$, $p < 0.01$), food-price shocks ($+5.54\text{ pp}$, $p < 0.01$), head education ($-2.54\text{ pp}$ per tier, $p < 0.01$), and agro-ecological greenness ($-3.48\text{ pp}$ per SD, $p < 0.01$) drive severe hunger. Out-of-wave Wave 5 ML targeting gains are largest at this extreme cutoff: expanded predictors raise `PR-AUC` (`0.3948` $\rightarrow$ `0.4023` LR; `0.3947` $\rightarrow$ `0.4059` RF) and increase Top 10% precision by **+3.8 percentage points** in Logistic Regression (44.8% $\rightarrow$ 48.6%) and **+3.6 percentage points** in Random Forest (46.5% $\rightarrow$ 50.1%; **1.76x lift** over random allocation).

---

## 7. Policy Implications and Conclusion

1. **Enrich PMT Registries with Asset, Tenure, and Spatial Data for Emergency Relief:** For tightly rationed transfers targeting the poorest 10 percent of households, augmenting demographic Proxy Means Tests with durable asset scores, dwelling and plot tenure, credit access, and satellite/road remoteness raises severe-hunger targeting precision to **50.1 percent** (1.76x lift) and moderate-to-severe hunger precision to **81.7 percent**.
2. **Deploy Regularized Linear Models and Price-Shock Triggers During Macro Crises:** Because **86.0 percent** of the 2023/24 food-insecurity surge stemmed from macroeconomic regime change rather than slow-moving asset depletion, shock-responsive cash transfer programs should pair L2-regularized linear scoring with high-frequency food-price monitors, geographic urban-vulnerability adjustments, and household demographic transition flags (recent widowhood or spousal separation).
3. **Integrate Experiential Food Security into Welfare Surveillance:** Because emergency health outlays and distress food purchases temporarily inflate measured expenditure during shocks, national statistical agencies should institutionalize standardized FIES modules alongside consumption aggregates to prevent under-counting crisis-induced nutritional deprivation.