# Financial Operations Analytics Pipeline
An end-to-end data engineering and predictive analytics pipeline designed for subscription-based businesses (SaaS, Banking, and Financial Services). This project integrates classical time-series forecasting, supervised machine learning for customer risk classification, cohort behavioral analysis, and unsupervised customer segmentation into an executive-ready reporting framework.

---

## 📌 Project Architecture & Flow
The project is built around a unified data lifecycle, moving from raw transactional ledgers to automated operational actions:

[ Raw Invoices / Master Profiles ] ──> [ Exploratory Data Analysis (EDA) ]
│
▼
[ Feature Engineering & Scaling ]
│
┌─────────────────────────────────────────────┼─────────────────────────────────────────────┐
▼                                             ▼                                             ▼
[ Time Series Forecasting ]             [ Churn Risk Classification ]              [ Customer Value Cohorts ]
• Seasonal Decomposition                • Stratified Train/Test Split              • Retention Decay Matrices
• Grid-Search ARIMA (p, d, q)           • Gradient Boosting & Random Forest        • RFM Quintile Segmentation
• Meta Prophet Engine                   • Probability Score Calibration            • LTV:CAC Unit Economics
│                                             │                                             │
└─────────────────────────────────────────────┼─────────────────────────────────────────────┘
▼
[ Executive Reports & Visual Dashboards ]
• 11-Panel Master Matrix View (PNG)
• Priority Save List (at_risk_customers.csv)
• Macro KPI Text Document (kpi_summary.txt)


---

## 📊 Core Analytical Frameworks

### 1. Data Generation & Relational Simulation
* **Interdependent Architecture:** Generates realistic, relational data spanning three tables linked via unique transactional and account foreign keys.
* **Behavioral Injection:** Uses non-linear statistical distributions ($\text{Poisson}$ distributions for engineering customer support ticket frequencies, and normal curves for product engagement scores) to simulate natural account health attributes.
* **Financial Variations:** Models dynamic payment variables by introducing expansion revenue metrics (5% random upgrade triggers multiplying baseline value by 1.2x to 1.5x) and micro billing deviations.

### 2. Exploratory Data Analysis & Business Auditing
* **Structural Auditing:** Profiles data matrices (`.shape`, `.dtypes`, `.describe()`) and monitors data integrity by running missing value calculations.
* **Transaction Ledger Profiling:** Aggregates raw transactional inputs to calculate global cash statistics (Total Revenue, Mean/Median Invoice sizing, payment processing preference distributions).
* **Macroscopic Business Question Mapping:** Sets up a structured framework to answer 15 distinct operational questions across revenue growth trajectories, customer churn liabilities, and cohort unit economics.
* **Baseline Diagnostic Dashboarding:** Outputs an initial multi-panel visualization matrix tracking segment splits, Monthly Recurring Revenue (MRR) allocations by tier, industry weight distributions, and raw customer usage skew.

### 3. Revenue Forecasting (Time Series Analysis)
* **Statistical Decomposition:** Extracts underlying business forces by stripping raw revenue into Trend, Seasonality, and Residual components.
* **Stationarity Testing:** Implements the **Augmented Dickey-Fuller (ADF)** statistical test to determine integrated variance and structural growth boundaries, applying automatic first-order differencing if non-stationarity ($p \ge 0.05$) is encountered.
* **Model Grid Search:** Executes an optimization search evaluating parameter combinations for $\text{ARIMA}(p, d, q)$ against the **Akaike Information Criterion (AIC)**.
* **Validation & Backtesting:** Scores forward-looking forecasts against a chronological 20% holdout validation dataset using Mean Absolute Percentage Error (**MAPE**), Root Mean Squared Error (**RMSE**), and **MAE**.
* **Meta Prophet Engine:** Employs a piece-wise linear curve-fitting model to manage non-linear historical trend-shifts and holiday anomalies.

### 4. Predictive Churn Modeling (Supervised Machine Learning)
* **Feature Engineering:** Converts raw system dates and transactional logs into dynamic behavioral indicators (e.g., `tickets_per_month`, `customer_age_days`, and categorical metrics mapped via `LabelEncoder`).
* **Multi-Model Training Matrix:** Evaluates performance thresholds concurrently across three classifiers:
  * **Logistic Regression** (Balanced class weights to account for operational class imbalances).
  * **Random Forest Classifier** (Restricted max-depth to control structural overfitting).
  * **Gradient Boosting Classifier** (Sequential tree-boosting optimized for non-linear behavioral traits).
* **Evaluation Matrix:** Validates predictions against independent stratified test groups focusing heavily on **Recall** (minimizing costly missed churn anomalies) and **ROC-AUC** scores.
* **Risk Stratification:** Transforms model probability outcomes into actionable business groupings (`Low`, `Medium`, `High`, `Very High` Risk) and automatically exports a targeted preservation list (`at_risk_customers.csv`).

### 5. Cohort & Retention Analysis
* **Cohort Decay Tracking:** Groups master account sets by their specific signup months and maps their retention decay rates across an indexed timeline matrix.
* **Revenue Cohort Matrices:** Separates user-volume decay from financial decay, computing **Net Revenue Retention (NRR)** and account expansion performance over time.

### 6. Behavioral RFM & Profitability Segmentation
* **RFM Score Assignment:** Divides active customer records into equal quintile boundaries ($20\%$ groupings) across **Recency** (days since last transaction), **Frequency** (total billing events), and **Monetary Value** (all-time spend).
* **Persona Mapping:** Runs custom classification routines to categorize users into tactical corporate segments (such as *Champions*, *At Risk*, or *Hibernating High Value*).
* **Unsupervised K-Means Clustering:** Employs an unsupervised clustering algorithm on scaled behavioral columns, determining the mathematical cluster density via the **Elbow Method** to discover hidden customer personas.
* **Unit Economics Matrix:** Audits marketing spend efficiency by tracking the **CLV to CAC Ratio** and calculating the exact **Payback Period** (months needed to recover customer acquisition costs).

---

## 📁 Repository Structure
PROJECT_FINANCE/
│
├── Financial_Operation_Analysis.ipynb     # Master Jupyter notebook containing entire pipeline
├── kpi_summary.txt                        # Automated text summary of high-level financial metrics
│
├── original data/                         # Immutable raw dataset environment
│   ├── financial_customers.csv            # Customer master demographic files
│   ├── financial_transactions.csv         # Full historical ledger cash events
│   └── monthly_revenue.csv                # Timed macro revenue snapshots
│
├── processed data/                        # Machine learning & operational downstream outputs
│   ├── at_risk_customers.csv              # High-probability churn accounts targeted for save plays
│   └── rfm_segmentation.csv               # Active client roster mapped to behavioral categories
│
└── financial_viz/                         # High-resolution dashboard visualization exports
├── 01_initial_exploration.png         # Initial diagnostic view (MRR splits, segment volume, raw baseline trend)
├── 02_ts_decomposition.png            # Trend, seasonality, and residual charts
├── 03_acf_pacf_analysis.png           # Autocorrelation matrices for model parameter tuning
├── 04_arima_forecast.png              # Classical time-series forecast with confidence bounds
├── 07_churn_analysis.png              # Demographic & behavioral churn driver distributions
├── 08_churn_model_evaluation.png      # Machine learning metric plots (ROC curves, confusion matrices)
├── 09_churn_feature_importance.png    # Top predictive variables driving customer attrition
├── 10_risk_stratification.png         # Customer distribution sorted by probability categories
├── 11_cohort_retention.png            # Customer volume retention decay heatmap
├── 12_revenue_cohorts.png             # Net revenue retention and expansion analytics
├── 13_rfm_analysis.png                # Core multi-dimensional behavioral scattering dashboard
├── 14_clv_analysis.png                # Unit economics plots (LTV curves & payback distributions)
├── 15_profitability_dashboard.png     # Waterfall charts tracking gross contribution profits
└── 16_FINAL_EXECUTIVE_DASHBOARD.png   # Master 11-panel executive analytics summary canvas


---

## 🛠️ Tech Stack & Dependencies
* **Core Environment:** Python 3.13+ / Jupyter Notebook
* **Data Engineering & Statistics:** `pandas`, `numpy`, `scipy`, `statsmodels`
* **Predictive Modeling & ML:** `scikit-learn` (Logistic Regression, Random Forest, Gradient Boosting, KMeans, Standard Scaler, Label Encoder)
* **Forecasting Engines:** `prophet` (Meta Facebook Prophet)
* **Visualization Suite:** `matplotlib`, `seaborn`

---

## 🚀 Future Roadmap: Resume Portfolio Expansion
*This section tracks the ongoing development plan to adapt this pipeline architecture for production resume indexing.*
- [x] **Phase 1:** Complete comprehensive curriculum course code review and finalize architectural framework patterns.
- [ ] **Phase 2:** Source an enterprise-scale real-world financial transaction dataset from Kaggle or UCI Machine Learning Repository.
- [ ] **Phase 3:** Refactor the codebase to manage real-world, messy production elements (unbalanced features, complex data nulls, dynamic time windows).
- [ ] **Phase 4:** Expand modeling scope by introducing advanced gradient boosting variants (`XGBoost`, `LightGBM`) and deep time-series models.