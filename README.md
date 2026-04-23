# Customer Journey Drop-Off Analyzer

## Overview
Customer Journey Drop-Off Analyzer is an end-to-end data science project for diagnosing where users abandon an ecommerce journey and what to do about it. It combines funnel analytics, supervised ML, experimentation, cohort and RFM analysis, and clustering to translate raw sessions into business actions. The output supports product, growth, and CRM teams with measurable conversion-impact insights.

## Project Structure
```text
customer_journey_analyzer/
|-- data/
|   |-- raw/
|   |   `-- sessions.csv                      # Source session-level dataset (15,000 rows)
|   `-- processed/
|       |-- funnel_summary.csv                # Funnel stage counts and drop-offs from notebook 02
|       |-- cohorts.csv                       # Cohort retention table from notebook 05
|       |-- rfm_scores.csv                    # RFM segment output from notebook 05
|       |-- scored_sessions.csv               # Session-level risk scores from notebook 07
|       `-- clustered_sessions.csv            # Session-level cluster labels from notebook 08
|-- notebooks/
|   |-- 01_data_generation.ipynb              # Synthetic data generator workflow (already complete)
|   |-- 02_eda_and_funnel_analysis.ipynb      # Funnel EDA + correlation heatmap + monthly trends
|   |-- 03_ml_dropoff_predictor.ipynb         # ML benchmarking + XGBoost tuning + SHAP
|   |-- 04_ab_test_simulation.ipynb           # A/B test simulation and statistical significance
|   |-- 05_cohort_and_rfm_analysis.ipynb      # Cohort retention and RFM segmentation
|   |-- 06_plotly_dashboard.ipynb             # Plotly visual layer and dashboard prep
|   |-- 07_model_scoring_pipeline.ipynb       # Batch scoring, risk labels, and risk visual breakdown
|   `-- 08_user_clustering.ipynb              # K-Means clustering, profile naming, and segment charts
|-- src/
|   |-- __init__.py                           # Package marker
|   |-- data_generator.py                     # Session simulation utilities
|   |-- funnel_analyzer.py                    # Funnel, stage, and drop-off analytics helpers
|   |-- ml_model.py                           # Model training, evaluation, and SHAP helper logic
|   |-- ab_testing.py                         # A/B simulation and hypothesis-testing utilities
|   |-- cohort_rfm.py                         # Cohort retention and RFM utilities
|   |-- visualizer.py                         # Charting utilities for analysis notebooks
|   `-- scorer.py                             # Model loading, scoring, and risk reporting pipeline
|-- outputs/
|   |-- figures/                              # Saved static plots from analysis notebooks
|   |-- models/
|   |   `-- best_model.pkl                    # Trained best model artifact
|   |-- reports/                              # Optional report exports
|   `-- dashboard_react.html                  # Browser dashboard artifact
|-- requirements.txt                          # Python dependencies
`-- README.md                                 # Project documentation
```

## Setup Instructions
1. Create a virtual environment:
```bash
python -m venv venv
```
2. Activate on Windows (PowerShell):
```powershell
.\venv\Scripts\Activate.ps1
```
3. Install dependencies:
```bash
pip install -r requirements.txt
```
4. Register a Jupyter kernel for the project:
```bash
python -m ipykernel install --user --name customer_journey_analyzer --display-name "Python (customer_journey_analyzer)"
```

## How to Run
1. Run `01_data_generation.ipynb` (optional if `sessions.csv` already exists): validates/generates raw sessions.
2. Run `02_eda_and_funnel_analysis.ipynb`: produces funnel summary, correlation visuals, and monthly trend plots.
3. Run `03_ml_dropoff_predictor.ipynb`: trains models, tunes XGBoost, compares ROC-AUC, and saves SHAP chart + model.
4. Run `04_ab_test_simulation.ipynb`: simulates treatment uplift and reports significance/revenue impact.
5. Run `05_cohort_and_rfm_analysis.ipynb`: creates cohort retention outputs and RFM segment scores.
6. Run `06_plotly_dashboard.ipynb`: prepares interactive dashboard assets.
7. Run `07_model_scoring_pipeline.ipynb`: scores sessions, generates risk charts, saves `data/processed/scored_sessions.csv`.
8. Run `08_user_clustering.ipynb`: builds K-Means clusters, names segments, saves `data/processed/clustered_sessions.csv`.

## Key Findings
| Analysis | Key Result | Business Impact |
|---|---|---|
| Funnel | 43% drop at checkout, overall 7% conversion | Checkout friction is the largest conversion leak and highest-priority fix area. |
| ML | XGBoost AUC 0.892, `cart_value` is top SHAP feature | Session value and intent signals can be used for high-confidence prioritization. |
| A/B Test | +21.6% uplift, p=0.00012, INR 145K monthly revenue lift | Treatment is statistically significant and financially meaningful for rollout. |
| Cohort | Jan cohort best at 42% M+1 retention | Retention tactics from Jan acquisition mix should be replicated across later cohorts. |
| RFM | Champions = 17.8% users, 34.6% revenue | Protect and expand Champions while targeted recovery programs focus on At-Risk users. |
| Clustering | 6 segments identified: Conversion-Ready Browsers (9.07% conv), High-Value Mobile Shoppers (avg cart 3824), Deep Research Browsers (12.30 pages, 2.17% conv), Friction-Affected Visitors (2.62s load, 3.17% conv), plus Quick Exits and Steady Considerers | Segment-specific messaging and UX fixes can be prioritized by value, intent depth, and friction profile. |

## Dashboard
Run a simple local server from the project root:
```bash
python -m http.server 8000
```
Then open:
- `http://localhost:8000/outputs/dashboard_react.html`

## Tech Stack
| Tool | Purpose | Version |
|---|---|---|
| pandas | Data wrangling and aggregation | 3.0.1 |
| numpy | Numerical operations | 2.4.2 |
| scikit-learn | Modeling, CV, preprocessing, clustering | 1.8.0 |
| xgboost | Gradient boosting classifier | 3.2.0 |
| shap | Model explainability | 0.50.0 |
| imbalanced-learn | SMOTE for class balancing | 0.14.1 |
| matplotlib | Core static visualization | 3.10.8 |
| seaborn | Statistical plotting | 0.13.2 |
| plotly | Interactive visualization | 6.6.0 |
| scipy | Statistical testing | 1.17.1 |
| joblib | Model serialization | 1.5.3 |
| jupyter | Notebook runtime | 1.1.1 |

## Author
- [Your Name]
