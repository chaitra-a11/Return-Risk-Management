"""Leakage-safe feature preparation for return-risk modeling."""

import pandas as pd


TARGET_COLUMN = "is_returned"
EXCLUDED_COLUMNS = [
    "order_id",
    "order_date",
    "customer_id",
    "seller_id",
    TARGET_COLUMN,
]
NUMERIC_FEATURES = [
    "product_price",
    "discount_pct",
    "quantity",
    "delivery_days",
    "customer_past_orders",
    "customer_past_returns",
    "product_rating",
    "size_or_variant_issue_flag",
    "customer_return_rate",
    "high_discount_flag",
    "slow_delivery_flag",
]
CATEGORICAL_FEATURES = [
    "product_category",
    "payment_method",
    "city_tier",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Derive features using order-time inputs only; omit IDs, date, and target."""
    features = orders.copy()
    features["customer_return_rate"] = (
        features["customer_past_returns"] / features["customer_past_orders"].clip(lower=1)
    )
    features["high_discount_flag"] = (features["discount_pct"] >= 25).astype(int)
    features["slow_delivery_flag"] = (features["delivery_days"] > 5).astype(int)
    return features[FEATURE_COLUMNS]
