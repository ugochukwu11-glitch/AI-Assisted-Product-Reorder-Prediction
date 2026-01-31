import gc
import pandas as pd
from sqlalchemy import create_engine

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# =================================================
# 1. Database connection
# =================================================

engine = create_engine(
    "postgresql://instacart_user:kelvinugo1@localhost:5432/instacart_ai",
    pool_pre_ping=True
)

# =================================================
# 2. Load data in CHUNKS (SAMPLED TABLE)
# =================================================

query = """
SELECT
    user_id,
    prior_purchases,
    orders_since_last_purchase,
    is_first_time_purchase,
    user_reorder_ratio,
    product_reorder_rate,
    order_number,
    target
FROM model_dataset_sample
"""

CHUNK_SIZE = 200_000
chunks = []

print("Loading data in chunks...")

for chunk in pd.read_sql(query, engine, chunksize=CHUNK_SIZE):
    chunks.append(chunk)

df = pd.concat(chunks, ignore_index=True)
del chunks
gc.collect()

print(f"Rows loaded: {len(df):,}")

# =================================================
# 3. Reduce memory footprint
# =================================================

float_cols = [
    "prior_purchases",
    "orders_since_last_purchase",
    "user_reorder_ratio",
    "product_reorder_rate",
]

for col in float_cols:
    df[col] = df[col].astype("float32")

df["order_number"] = df["order_number"].astype("int16")
df["is_first_time_purchase"] = df["is_first_time_purchase"].astype("int8")
df["target"] = df["target"].astype("int8")

gc.collect()

# =================================================
# 4. Handle missing values (STRUCTURAL ONLY)
# =================================================

df["orders_since_last_purchase"] = df["orders_since_last_purchase"].fillna(999)
df["user_reorder_ratio"] = df["user_reorder_ratio"].fillna(0)
df["product_reorder_rate"] = df["product_reorder_rate"].fillna(0)

assert df.isna().sum().sum() == 0, "NaNs still present!"

# =================================================
# 5. USER-AWARE TRAIN / VALIDATION SPLIT
# =================================================

users = df["user_id"].unique()
users = pd.Series(users).sample(frac=1, random_state=42).values

split = int(len(users) * 0.8)

train_users = set(users[:split])
val_users   = set(users[split:])

train_df = df[df["user_id"].isin(train_users)]
val_df   = df[df["user_id"].isin(val_users)]

X_train = train_df.drop(columns=["target", "order_number", "user_id"])
y_train = train_df["target"]

X_val = val_df.drop(columns=["target", "order_number", "user_id"])
y_val = val_df["target"]

del df, train_df, val_df
gc.collect()

print("Train rows:", X_train.shape[0])
print("Validation rows:", X_val.shape[0])

# =================================================
# 6. Train Logistic Regression WITH SCALING
# =================================================

pipe = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            solver="lbfgs"
        ))
    ]
)

print("Training model with scaling...")
pipe.fit(X_train, y_train)

# =================================================
# 7. Evaluate (AUC)
# =================================================

y_pred_proba = pipe.predict_proba(X_val)[:, 1]
auc = roc_auc_score(y_val, y_pred_proba)

print(f"\nAUC: {auc:.4f}")

# =================================================
# 8. Threshold tuning (BUSINESS STEP)
# =================================================

thresholds = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]

for t in thresholds:
    preds = (y_pred_proba >= t).astype(int)
    print(f"\nThreshold = {t}")
    print(classification_report(y_val, preds, digits=3))

# =================================================
# 9. Interpret coefficients (SCALED)
# =================================================

coefficients = pd.Series(
    pipe.named_steps["logreg"].coef_[0],
    index=X_train.columns
).sort_values(ascending=False)

print("\nTop Positive Drivers:")
print(coefficients.head(5))

print("\nTop Negative Drivers:")
print(coefficients.tail(5))
