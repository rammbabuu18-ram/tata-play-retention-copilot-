
import json
import pandas as pd

from pydantic import BaseModel, ValidationError
from typing import Literal

from llm_client import call_llm
from features import build_subscriber_features


class RetentionBrief(BaseModel):
    """Validate the AI-generated retention recommendation."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def build_brief(subscriber_id, retrieve_fn):
    """
    Build and validate a retention brief for one subscriber.
    """

    # 1. Load the saved churn model
    import joblib

    model = joblib.load("outputs/churn_model.joblib")

    # 2. Load the subscriber's churn probability
    priority = pd.read_csv("outputs/retention_priority.csv")

    matching = priority[
        priority["subscriber_id"] == subscriber_id
    ]

    if matching.empty:
        raise ValueError("Subscriber not found in retention priority list.")

    original_probability = float(
        matching.iloc[0]["churn_probability"]
    )

    # 3. Build all 16 model features
    features = build_subscriber_features(subscriber_id)

    new_probability = float(
        model.predict_proba(features)[0, 1]
    )

    # Check that the new probability matches Part B
    assert round(new_probability, 4) == round(
        original_probability, 4
    ), "Churn probability does not match Part B."

    # 4. Assign risk band
    if new_probability >= 0.40:
        risk_band = "High"
    elif new_probability >= 0.20:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    # 5. Read subscriber facts from SQLite
    import sqlite3

    conn = sqlite3.connect("data/tataplay.db")

    subscriber = pd.read_sql_query(
        """
        SELECT tenure_months
        FROM subscribers
        WHERE subscriber_id = ?
        """,
        conn,
        params=(subscriber_id,)
    )

    failed = pd.read_sql_query(
        """
        SELECT COUNT(*) AS failed_count
        FROM recharges
        WHERE subscriber_id = ?
          AND status = 'failed'
          AND recharge_date >= '2025-10-01'
          AND recharge_date <= '2026-03-31'
        """,
        conn,
        params=(subscriber_id,)
    )

    conn.close()

    tenure_months = int(subscriber.iloc[0]["tenure_months"])
    n_failed = int(failed.iloc[0]["failed_count"])

    # 6. Read subscriber segment
    segments = pd.read_csv("outputs/segments.csv")

    segment_row = segments[
        segments["subscriber_id"] == subscriber_id
    ]

    if segment_row.empty:
        raise ValueError("Subscriber segment not found.")

    segment = str(segment_row.iloc[0]["segment_name"])

    # 7. Retrieve the top 3 policy chunks
    query = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{n_failed} failed recharges"
    )

    retrieved = retrieve_fn(query, k=3)

    context = ""

    for item in retrieved:
        context += (
            f"[{item['source']}]\n"
            f"{item['text']}\n\n"
        )

    # 8. Prepare exact subscriber facts
    facts = (
        f"FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed}\n"
        f"segment: {segment}\n\n"
        f"POLICY CONTEXT:\n"
        f"{context}"
    )

    system_message = """
RETENTION BRIEF

You are a subscriber retention assistant.

Use only the provided policy context and subscriber facts.

Choose the recommended action according to the policy rules.
If the risk band is Medium or Low, recommend no offer.

Return exactly one valid JSON object with these fields:
subscriber_id
risk_band
recommended_action
policy_source

Do not include Markdown or explanations outside the JSON.
The policy_source must be retention_offers_policy.txt.
"""

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": facts}
    ]

    # 9. Call AI and validate, retrying up to two times
    valid_brief = None
    attempts = 0
    last_error = None

    for attempt in range(3):
        attempts += 1

        reply = call_llm(messages)

        try:
            brief = RetentionBrief.model_validate_json(reply)

            if brief.subscriber_id != subscriber_id:
                raise ValueError("Incorrect subscriber ID.")

            if brief.risk_band != risk_band:
                raise ValueError("Incorrect risk band.")

            if brief.policy_source != "retention_offers_policy.txt":
                raise ValueError("Incorrect policy source.")

            valid_brief = brief
            break

        except (ValidationError, ValueError, json.JSONDecodeError) as error:

            last_error = str(error)

            messages.append({
                "role": "assistant",
                "content": reply
            })

            messages.append({
                "role": "user",
                "content": "VALIDATION ERROR: " + last_error
            })

    if valid_brief is None:
        raise ValueError(
            f"Could not create valid brief for {subscriber_id}: "
            f"{last_error}"
        )

    # 10. Return facts and validated brief
    return {
        "subscriber_id": subscriber_id,
        "churn_probability": round(new_probability, 6),
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": n_failed,
        "segment": segment,
        "attempts": attempts,
        "status": "valid",
        "brief": valid_brief.model_dump()
    }
