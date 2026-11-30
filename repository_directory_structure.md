nigeria-ghs-food-security-targeting/
├── README.md
├── requirements.txt
├── .gitignore
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/                                  # NBS / World Bank LSMS-ISA Wave 1–5 files (gitignored)
│   └── processed/
│       └── ghs_panel_waves1_5.parquet        # Harmonized 5-wave panel (24,242 HH-waves)
├── notebooks/
│   ├── 01_data_audit_and_schema.ipynb
│   ├── 02_panel_harmonization_w1_w5.ipynb
│   ├── 03_longitudinal_eda_and_transitions.ipynb
│   ├── 04_twfe_panel_econometrics.ipynb
│   ├── 05b_deep_empirical_analysis.ipynb
│   ├── 05c_pillars4_6_cre_state_dynamics.ipynb
│   └── 06_ml_food_security_targeting.ipynb
├── outputs/
│   ├── figures/
│   │   ├── fig1_food_insecurity_shocks_trend.png
│   │   ├── fig_phase5b_deep_empirical_analysis.png
│   │   ├── fig_clean_meal_frequency.png
│   │   └── fig3_upgraded_ml_targeting_equity.png
│   ├── models/
│   │   └── food_security_targeting_bundle.joblib
│   └── tables/
│       ├── table1_weighted_wave_trends.csv
│       ├── table_p1_shortage_by_welfare_quintile.csv
│       ├── table_p1b_fies_by_welfare_quintile.csv
│       ├── table_p2a_education_gradient.csv
│       ├── table_p3_twfe_shock_interactions_shortage.csv
│       ├── table_p5a_twfe_urban.csv
│       ├── table_p5b_twfe_rural.csv
│       ├── table_p6a_state_ranking_w5.csv
│       ├── table_p6b_mundlak_cre_state_dependence.csv
│       ├── table_p6c_balanced_5wave_twfe.csv
│       ├── table5b_policy_budget_tradeoffs.csv
│       ├── table6a_upgraded_ml_regimes_w5.csv
│       └── table6b_subgroup_equity_audit_w5.csv
└── paper/
    └── Nigeria_GHS_Food_Security_Targeting_Working_Paper.docx