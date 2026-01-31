import joblib
import pandas as pd
import requests
import json
from sqlalchemy import create_engine


# =================================================
# Load model artifacts
# =================================================

model = joblib.load("artifacts/lgbm_reorder_model.pkl")
feature_names = joblib.load("artifacts/feature_names.pkl")


# =================================================
# Load sample data
# =================================================

engine = create_engine(
    "postgresql://instacart_user:kelvinugo1@localhost:5432/instacart_ai"
)

query = """
SELECT
    prior_purchases,
    orders_since_last_purchase,
    is_first_time_purchase,
    user_reorder_ratio,
    product_reorder_rate
FROM model_dataset
ORDER BY random()
LIMIT 10
"""

X_sample = pd.read_sql(query, engine)
X_sample = X_sample[feature_names]


# =================================================
# Model signal extraction
# =================================================

def get_model_signal(model, X_row):
    prob = model.predict(X_row)[0]
    contribs = model.predict(X_row, pred_contrib=True)[0]
    return prob, contribs


# =================================================
# Payload builder (FIXED)
# =================================================

def build_insight_payload(prob, contribs, feature_names, top_k=3):
    attributions = pd.Series(
        contribs[:-1],
        index=feature_names
    ).sort_values(key=abs, ascending=False)

    top = attributions.head(top_k)

    payload = {
        "predicted_reorder_probability": f"{round(prob * 100, 1)}%",
        "key_drivers": [
            {
                "feature": f,
                "impact": "increases" if v > 0 else "decreases"
            }
            for f, v in top.items()
        ]
    }

    return payload



# =================================================
# Ollama explanation layer
# =================================================

def explain_with_ollama(payload):
    prompt = f"""
You are an analytics explanation engine.

You are given a probabilistic prediction and feature attribution signals
produced by a machine-learning model.

STRICT RULES:
- Describe WHAT the model predicts and WHICH signals most influenced it
- Do NOT imply causality or real-world actions
- Do NOT give recommendations or advice
- Do NOT mention numeric values other than the predicted probability
- Refer to the prediction as a "reorder probability"
- Use neutral, analytical language
- Refer to the system simply as "the model"
- Write exactly 1–2 concise sentences

Insight payload:
{json.dumps(payload, indent=2)}

Explanation:
"""

    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "mistral",
            "prompt": prompt,
            "temperature": 0.2,
            "stream": False
        },
        timeout=60
    )

    r.raise_for_status()
    return r.json()["response"].strip()


# =================================================
# End-to-end execution
# =================================================
X_sample = X_sample.iloc[[1]]
for i in range(len(X_sample)):
    row = X_sample.iloc[[i]]

    prob, contribs = get_model_signal(model, row)
    payload = build_insight_payload(prob, contribs, feature_names)

    explanation = explain_with_ollama(payload)

    print("\nPayload:")
    print(payload)

    print("\nAI Insight:")
    print(explanation)
