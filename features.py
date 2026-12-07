
import sqlite3
import pandas as pd
import numpy as np


def build_subscriber_features(subscriber_id, db_path="data/tataplay.db"):
    """
    Build the 16 churn-model features for one subscriber.
    Recharge features are calculated as of 2026-03-31.
    """

    conn = sqlite3.connect(db_path)

    query = """
    SELECT
        s.subscriber_id,
        s.tenure_months,
        s.age,
        s.add_on_count,
        s.monthly_recharge_inr,
        s.hours_watched_per_week,
        s.hd_hours_per_week,
        s.sports_hours_per_week,
        s.channels_watched,
        s.support_calls_90d,
        s.city,
        s.plan_id,
        s.payment_mode,
        s.auto_renew,

        COALESCE(r.n_success_6m, 0) AS n_success_6m,
        COALESCE(r.n_failed_6m, 0) AS n_failed_6m,
        r.last_success_date

    FROM subscribers s

    LEFT JOIN (
        SELECT
            subscriber_id,

            SUM(CASE
                WHEN status = 'success' THEN 1
                ELSE 0
            END) AS n_success_6m,

            SUM(CASE
                WHEN status = 'failed' THEN 1
                ELSE 0
            END) AS n_failed_6m,

            MAX(CASE
                WHEN status = 'success' THEN recharge_date
                ELSE NULL
            END) AS last_success_date

        FROM recharges

        WHERE recharge_date >= '2025-10-01'
          AND recharge_date <= '2026-03-31'

        GROUP BY subscriber_id
    ) r ON s.subscriber_id = r.subscriber_id

    WHERE s.subscriber_id = ?
    """

    df = pd.read_sql_query(
        query,
        conn,
        params=(subscriber_id,)
    )

    conn.close()

    if df.empty:
        raise ValueError(f"Subscriber not found: {subscriber_id}")

    cutoff_date = pd.Timestamp("2026-03-31")

    last_date = pd.to_datetime(df["last_success_date"])

    df["recency_days"] = (
        cutoff_date - last_date
    ).dt.days

    df = df.drop(columns=["last_success_date"])

    # Convert missing database values to NaN
    df = df.replace({None: np.nan})

    feature_columns = [
        "tenure_months",
        "age",
        "add_on_count",
        "monthly_recharge_inr",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
        "n_success_6m",
        "n_failed_6m",
        "recency_days",
        "city",
        "plan_id",
        "payment_mode",
        "auto_renew"
    ]

    return df[feature_columns]
