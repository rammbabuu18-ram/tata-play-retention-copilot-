
# Tata Play Subscriber Retention & Support Copilot

## Project Overview

This project focuses on analyzing Tata Play subscriber data, understanding customer churn, identifying revenue at risk, and building an AI-powered customer support copilot.

## Part A: Data Foundation

### 1. Data Cleaning

Three datasets were prepared:

- subscribers.csv
- recharges.csv
- plans.csv

**Subscriber cleaning:**
- Removed 15 duplicate records.
- Standardized city names.
- Standardized auto-renew values.
- Preserved missing values without filling them.

**Recharge cleaning:**
- Removed 60 exact duplicate records.
- Rebuilt 364 unique invalid amount records.
- Standardized recharge status values.
- Converted recharge dates into datetime format.
- Removed 10 orphan recharge records belonging to unknown subscribers.

**Plans cleaning:**
- Copied the original plans dataset without modification.

### 2. Final Clean Dataset

| Dataset | Rows |
|---|---:|
| Subscribers | 2,400 |
| Recharges | 12,985 |
| Plans | 6 |

### 3. Recharge Validation

| Status | Records |
|---|---:|
| Success | 11,442 |
| Failed | 1,422 |
| Pending | 121 |

Total successful recharge revenue: INR 6,457,573.

### 4. SQLite Database

Created the database:

`data/tataplay.db`

Database tables:
- subscribers
- recharges
- plans

### 5. SQL Queries

Four SQL queries were created in `sql/queries.sql`:

1. Revenue by plan.
2. Subscribers who never successfully recharged.
3. City-wise subscriber ranking.
4. Running recharge total for subscriber TP00010.

### 6. SQL Validation Results

- Subscribers who never successfully recharged: 76.
- TP00010 successful recharges: 5.
- TP00010 final running total: INR 2,490.

### 7. Project Structure

```text
Tata-Play-Project/
│
├── generate_data.py
├── mock_llm.py
├── README.md
│
├── data/
│   ├── raw/
│   ├── clean/
│   │   ├── subscribers.csv
│   │   ├── recharges.csv
│   │   └── plans.csv
│   ├── policies/
│   └── tataplay.db
│
├── outputs/
│   └── cleaning_audit.txt
│
└── sql/
    └── queries.sql



# Part B — Churn Prediction

## 1. Problem Framing

The objective is to predict which Tata Play subscribers are likely to churn so the retention team can contact them before they leave.

- **Target column:** `churned`
- **Problem type:** Binary classification
- **Class balance:** 514 churners out of 2,400 subscribers (21.42%)
- **Missed churner cost:** ₹1,200
- **Unnecessary retention offer cost:** ₹300

## 2. Modeling Dataset and Data Leakage

Recharge behaviour features were created using recharge records from 1 October 2025 to 31 March 2026.

Features include:
- `n_success_6m`
- `n_failed_6m`
- `recency_days`

The dataset was split using stratified sampling and random_state=42.

| Dataset | Rows | Churners |
|---|---:|---:|
| Training | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

The following columns were excluded from the final models because they contain data leakage:

- `closure_request_logged`
- `next_cycle_recharge_inr`

A leakage experiment showed validation F1 of 0.961 with leakage columns versus 0.509 without them. This confirmed that they must not be used for genuine churn prediction.

## 3. Preprocessing

A scikit-learn ColumnTransformer was used:

- Numeric features: median imputation and StandardScaler.
- Categorical features: most-frequent imputation and OneHotEncoder.
- Unknown categories are handled using `handle_unknown="ignore"`.

The preprocessing pipeline was fitted using training data only. The transformed dataset contained 32 features.

## 4. Models and Evaluation

Models evaluated:
- Majority-class baseline
- Logistic Regression
- Decision Tree
- Random Forest

The unrestricted Decision Tree and Random Forest achieved perfect training accuracy, indicating overfitting.

The Decision Tree depth experiment achieved its best validation F1 of 0.545 at depth 6.

### Cross-validation tuning

Stratified 5-fold cross-validation was used, with F1 as the scoring metric.

| Model | Best parameters | Mean CV F1 | CV standard deviation |
|---|---|---:|---:|
| Logistic Regression | C=10 | 0.506 | 0.029 |
| Random Forest | max_depth=8, max_features=5, n_estimators=50 | 0.456 | 0.046 |

## 5. Business Cost and Threshold Selection

The cost formula was:

Business Cost = (False Negatives × ₹1,200) + (False Positives × ₹300)

Thresholds from 0.10 to 0.90 were evaluated using validation data only.

| Model | Selected threshold | Validation business cost |
|---|---:|---:|
| Logistic Regression | 0.20 | ₹56,700 |
| Random Forest | 0.30 | ₹51,600 |

Random Forest was selected because it achieved the lowest validation business cost.

## 6. Final Test Results

The selected Random Forest model was evaluated on the untouched test dataset.

- Selected threshold: 0.30
- True Negatives: 315
- False Positives: 62
- False Negatives: 33
- True Positives: 70
- Accuracy: 0.802
- Precision: 0.530
- Recall: 0.680
- F1 score: 0.596
- Test business cost: ₹58,200

The no-action business cost was ₹123,600. The selected model reduced this cost by ₹65,400.

The model passed all required targets:
- Test business cost ≤ ₹74,160
- Recall ≥ 0.55
- F1 ≥ 0.50

## 7. Feature Importance and Interpretation

Top Random Forest features:

| Feature | Importance |
|---|---:|
| support_calls_90d | 0.2129 |
| n_success_6m | 0.0852 |
| recency_days | 0.0836 |
| tenure_months | 0.0729 |
| hd_hours_per_week | 0.0646 |

Important Logistic Regression coefficients:

- `support_calls_90d`: +1.0738
- `n_failed_6m`: +0.2140
- `tenure_months`: -0.5124
- `auto_renew_Yes`: -1.3280

These values indicate associations learned by the models, not proof of causation.

## 8. Saved Outputs

- `outputs/churn_model.joblib` — saved Random Forest pipeline, including preprocessing.
- `outputs/test_scores.csv` — churn probabilities and actual churn labels for all 480 test subscribers.

The saved model was reloaded successfully, and its predictions matched the original model predictions.

The test dataset was not used to fit preprocessing, tune model parameters, or select the decision threshold. It was reserved for final evaluation.


# Part C — Customer Segmentation, Spend Prediction and Revenue at Risk

## 1. K-Means Customer Segmentation

Used all 2,400 clean subscribers and three features:
- tenure_months
- hours_watched_per_week
- monthly_recharge_inr

StandardScaler was fitted before K-Means. Tested K values from 2 to 8 using
KMeans(n_clusters=K, n_init=10, random_state=42).

| K | Inertia | Silhouette |
|---|---:|---:|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

Selected K=4 from the permitted choices (3, 4, 5), considering the elbow,
silhouette results and business interpretability. K=8 has lower inertia
because adding clusters reduces within-cluster distances. K=2 has the
highest silhouette, but it creates only two broad groups and is less useful
for targeted business actions. Neither metric alone determines the best
business segmentation.

### Segment profiles

| Segment ID | Segment name | Subscribers | Mean tenure (months) | Mean weekly viewing hours | Mean monthly recharge (INR) | Churn rate |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Budget Viewers | 593 | 23.58 | 7.08 | 301.33 | 22% |
| 1 | Loyal Regulars | 543 | 34.16 | 22.24 | 559.73 | 13% |
| 2 | Premium Subscribers | 480 | 34.20 | 33.64 | 942.32 | 11% |
| 3 | At-Risk Subscribers | 784 | 6.32 | 14.85 | 513.51 | 33% |

Churn was used only to profile the clusters, not to create them.
Premium Subscribers have the highest average recharge. At-Risk Subscribers
have the highest churn rate. Cluster IDs are labels, not rankings.

### Business actions

- Budget Viewers: Offer affordable add-ons and suitable plan upgrades.
- Loyal Regulars: Encourage auto-renewal and continued engagement.
- Premium Subscribers: Protect high-value subscribers with premium benefits.
- At-Risk Subscribers: Prioritize retention calls and personalized offers.

### New subscriber assignment

For a subscriber with tenure=4 months, weekly viewing=15 hours and
monthly recharge=INR 520, the nearest centroid was segment 3.
The manual Euclidean-distance calculation agreed with kmeans.predict().

Saved all subscriber assignments to `outputs/segments.csv` (2,400 rows).

## 2. Next-Cycle Recharge Spend Prediction

Used only subscribers who did not churn (1,886 rows). The split produced
1,508 training rows and 378 test rows.

Seven input features:
- monthly_recharge_inr
- tenure_months
- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched
- support_calls_90d

The target was `next_cycle_recharge_inr`. StandardScaler was used inside
each modeling pipeline. Ridge and Lasso alpha values were selected with
5-fold GridSearchCV and R² scoring, using training data only.

### Correlation analysis

The following feature pairs had absolute correlation greater than 0.9:

| Feature pair | Correlation |
|---|---:|
| hours_watched_per_week and hd_hours_per_week | 0.979 |
| hours_watched_per_week and sports_hours_per_week | 0.947 |
| hours_watched_per_week and channels_watched | 0.938 |
| hd_hours_per_week and sports_hours_per_week | 0.927 |
| hd_hours_per_week and channels_watched | 0.921 |

These strong correlations indicate overlapping information between some
viewing-related features.

### Model comparison

| Model | Best alpha | Cross-validation R² | Test R² | MAE (INR) | RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| Linear Regression | N/A | 0.9941 | 0.993 | 20.16 | 24.70 |
| Ridge Regression | 0.01 | 0.9941 | 0.993 | 20.16 | 24.70 |
| Lasso Regression | 0.1 | 0.9941 | 0.993 | 20.11 | 24.65 |

Lasso assigned exactly zero coefficients to:
- tenure_months
- hours_watched_per_week
- channels_watched

With highly correlated inputs, Lasso can remove redundant features by
shrinking their coefficients to zero. This does not mean those features
are universally unimportant.

### Coefficient stability experiment

Five experiments each used an 80% subsample of the training data.
The population standard deviation (ddof=0) of the
hours_watched_per_week coefficient was:

| Model | Coefficient standard deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge Regression (alpha=30) | 0.8955 |

Ridge produced a smaller standard deviation, indicating more stable
coefficients under changes in the training sample. This is useful when
features are highly correlated.

## 3. Revenue at Risk and Retention Priorities

Used the best Ridge model to predict next-cycle recharge for all 480
Part B test subscribers, including subscribers who actually churned.

Revenue at risk was calculated as:

`churn_probability * predicted_next_recharge_inr`

The 15 subscribers with the highest estimated revenue at risk were saved
to `outputs/retention_priority.csv`.

- Total revenue at risk among the top 15: INR 8,949.51.
- Actually churned among the top 15: 13 out of 15.
- Assignment acceptance target: at least 9 out of 15 actually churned.

This is an illustrative retrospective analysis: the Part B test subscribers'
actual churn outcomes are already known. It is not a forward-looking
evaluation of future retention performance.

### Part C output files

- `outputs/segments.csv` — 2,400 rows with subscriber ID, segment ID and segment name.
- `outputs/retention_priority.csv` — 15 rows with churn probability,
  predicted next recharge, revenue at risk, segment name and actual churn label.
