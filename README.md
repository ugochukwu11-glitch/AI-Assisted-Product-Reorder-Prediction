# Product Reorder Prediction with AI-Assisted Insights

This project builds an end-to-end machine learning system that predicts the
probability that a user will reorder a specific product in their next purchase.
It combines large-scale SQL feature engineering, gradient-boosted modeling,
and AI-assisted interpretation grounded in model attribution signals.

---

## Problem Overview

Rather than predicting whether a customer will reorder *in general*, the task
is framed at the **user–product level**:

> Given a user’s historical behavior and a product’s reorder characteristics,
> can we estimate the probability that the user will reorder that specific product
> in their next order?

This framing mirrors real e-commerce decisions such as demand forecasting,
replenishment planning, and personalization.

---

## Dataset

The project is based on the **Instacart Market Basket Analysis** dataset, which
contains tens of millions of order–product interactions across users and time.

Raw transactional tables were not suitable for direct modeling, so the data was
restructured through SQL-based aggregation into modeling-ready tables.

### Core Tables
- `orders`
- `order_products__prior`
- `order_products__train`
- `products`
- `aisles`, `departments`

### Engineered Tables
- User–product historical summaries
- User-level reorder behavior statistics
- Product-level reorder frequencies
- Final denormalized model dataset

All features were derived strictly from **historical orders only**, ensuring
no temporal leakage.

---

## Feature Engineering (SQL-First)

Feature engineering was performed in SQL to:
- Handle large-scale data efficiently
- Maintain full control over aggregations and joins
- Preserve temporal integrity
- Reduce memory pressure during modeling

Key features include:
- Prior purchase count per user–product
- Orders since last purchase
- User-level reorder ratio
- Product-level reorder rate
- First-time purchase indicators

---

## Modeling Approach

A LightGBM classifier was used due to its strong performance on structured
tabular data and its ability to produce per-instance attribution signals.

### Evaluation Focus
- ROC-AUC (ranking quality)
- Precision–recall trade-offs at different thresholds
- Behavior across low- and high-confidence predictions

Accuracy was not emphasized due to class imbalance and business context.

---

## Model Explainability

Each prediction is accompanied by **feature attribution signals** that indicate
which inputs pushed the probability higher or lower.

These signals describe **model behavior**, not causality.

---

## AI-Assisted Insight Layer

To make predictions accessible to non-technical stakeholders, a constrained
local LLM (via Ollama + Mistral) is used to translate attribution signals into
short, neutral explanations.

The AI layer:
- Does NOT generate predictions
- Does NOT give recommendations
- Does NOT infer causality
- Only summarizes existing model outputs

---

## System Architecture

1. SQL-based feature construction at scale
2. Supervised ML for probabilistic prediction
3. Attribution-based interpretability
4. AI-assisted explanation layer

---

## Tech Stack

- Python, Pandas, NumPy
- SQL (PostgreSQL)
- LightGBM
- Scikit-learn
- Ollama (Mistral)
- Git

---

## Key Takeaway

The majority of the project’s complexity lies in **data modeling and feature
construction**, not algorithm selection. The system is designed for reliability,
interpretability, and real-world decision support.

