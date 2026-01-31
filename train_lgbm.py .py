import gc
import pandas as pd
from sqlalchemy import create_engine
import joblib

import lightgbm as lgb
from sklearn.metrics import roc_auc_score, classification_report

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
# 4. Handle missing values
# =================================================

df["orders_since_last_purchase"] = df["orders_since_last_purchase"].fillna(999)
df["user_reorder_ratio"] = df["user_reorder_ratio"].fillna(0)
df["product_reorder_rate"] = df["product_reorder_rate"].fillna(0)

assert df.isna().sum().sum() == 0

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
# 6. Train LightGBM
# =================================================

lgb_train = lgb.Dataset(X_train, label=y_train)
lgb_val   = lgb.Dataset(X_val, label=y_val, reference=lgb_train)

params = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "verbosity": -1,
    "seed": 42,
}

print("Training LightGBM...")

model = lgb.train(
    params,
    lgb_train,
    num_boost_round=1000,
    valid_sets=[lgb_train, lgb_val],
    valid_names=["train", "val"],
    callbacks=[
        lgb.early_stopping(stopping_rounds=50),
        lgb.log_evaluation(50)
    ]
)


# =================================================
# 7. Evaluate
# =================================================

y_pred_proba = model.predict(X_val, num_iteration=model.best_iteration)

auc = roc_auc_score(y_val, y_pred_proba)
print(f"\nLightGBM AUC: {auc:.4f}")

# Threshold comparison at 0.3 (recommended baseline)
y_pred = (y_pred_proba >= 0.3).astype(int)

print("\nClassification Report (threshold=0.3):")
print(classification_report(y_val, y_pred, digits=3))

# =================================================
# 8. Feature importance
# =================================================

importance = pd.Series(
    model.feature_importance(importance_type="gain"),
    index=X_train.columns
).sort_values(ascending=False)

print("\nTop Feature Importances:")
print(importance)



joblib.dump(model, "artifacts/lgbm_reorder_model.pkl")
joblib.dump(list(X_train.columns), "artifacts/feature_names.pkl")
