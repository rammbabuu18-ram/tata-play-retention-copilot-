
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
