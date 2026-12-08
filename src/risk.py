"""Return-probability scoring, order-level reasons, and management actions."""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.features import build_features


REASON_FEATURE_GROUPS = {
    "discount": ("discount_pct", "high_discount_flag"),
    "delivery": ("delivery_days", "slow_delivery_flag"),
    "history": ("customer_return_rate", "customer_past_returns"),
    "payment": ("payment_method_COD",),
    "fashion": ("product_category_Fashion",),
    "variant": ("size_or_variant_issue_flag",),
    "rating": ("product_rating",),
    "city": ("city_tier_Tier 3",),
}


def assign_risk_band(
    probability: float, low_threshold: float = 0.30, high_threshold: float = 0.60
) -> str:
    """Bucket a probability using editable thresholds in the range [0, 1]."""
    if not 0 <= low_threshold < high_threshold <= 1:
        raise ValueError("Thresholds must satisfy 0 <= low < high <= 1.")
    if probability < low_threshold:
        return "Low"
    if probability <= high_threshold:
        return "Medium"
    return "High"


def _reason_text(group: str, order: pd.Series) -> str:
    if group == "discount":
        return f"High discount ({order['discount_pct']:.0f}%)"
    if group == "delivery":
        return f"Slow delivery ({int(order['delivery_days'])} days)"
    if group == "history":
        return (
            f"Customer has returned {order['customer_past_returns']} of "
            f"{order['customer_past_orders']} prior orders"
        )
    if group == "payment":
        return "Cash on delivery (COD)"
    if group == "fashion":
        return "Fashion orders have elevated return risk"
    if group == "variant":
        return "Size or variant issue flagged"
    if group == "rating":
        return f"Low product rating ({order['product_rating']:.1f}/5)"
    return "Tier 3 city"


def _order_reasons(
    order: pd.Series, contributions: np.ndarray, feature_names: np.ndarray
) -> str:
    group_contributions = {group: 0.0 for group in REASON_FEATURE_GROUPS}
    for feature_name, contribution in zip(feature_names, contributions):
        if contribution <= 0:
            continue
        plain_name = feature_name.replace("numeric__", "").replace(
            "categorical__", ""
        )
        for group, matching_features in REASON_FEATURE_GROUPS.items():
            if any(
                plain_name == feature or plain_name.startswith(f"{feature}_")
                for feature in matching_features
            ):
                group_contributions[group] += float(contribution)

    active_reasons = {
        "discount": order["discount_pct"] >= 25,
        "delivery": order["delivery_days"] > 5,
        "history": order["customer_past_returns"] > 0,
        "payment": order["payment_method"] == "COD",
        "fashion": order["product_category"] == "Fashion",
        "variant": order["size_or_variant_issue_flag"] == 1,
        "rating": order["product_rating"] < 3.5,
        "city": order["city_tier"] == "Tier 3",
    }
    ranked_groups = sorted(
        (
            (score, group)
            for group, score in group_contributions.items()
            if score > 0 and active_reasons[group]
        ),
        reverse=True,
    )
    reasons = [_reason_text(group, order) for _, group in ranked_groups[:3]]
    if not reasons:
        return "Combined order characteristics elevate the model score."
    return "; ".join(reasons)


def score_orders(
    model: Pipeline,
    orders: pd.DataFrame,
    low_threshold: float = 0.30,
    high_threshold: float = 0.60,
) -> pd.DataFrame:
    """Return each order with its probability, risk band, and top positive drivers."""
    if not 0 <= low_threshold < high_threshold <= 1:
        raise ValueError("Thresholds must satisfy 0 <= low < high <= 1.")
    features = build_features(orders)
    probabilities = model.predict_proba(features)[:, 1]
    scored = orders.copy()
    scored["return_probability"] = probabilities
    scored["return_probability_pct"] = probabilities * 100
    scored["risk_band"] = [
        assign_risk_band(probability, low_threshold, high_threshold)
        for probability in probabilities
    ]

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    if hasattr(classifier, "coef_"):
        encoded_features = preprocessor.transform(features)
        if hasattr(encoded_features, "toarray"):
            encoded_features = encoded_features.toarray()
        contributions = encoded_features * classifier.coef_[0]
        feature_names = preprocessor.get_feature_names_out()
        scored["top_reasons"] = [
            _order_reasons(
                orders.iloc[index],
                contributions[index],
                feature_names,
            )
            for index in range(len(orders))
        ]
    else:
        scored["top_reasons"] = "Review order characteristics for risk drivers."
    return scored


def suggest_action(risk_band: str, order: pd.Series) -> str:
    """Provide an interpretable, band-specific operational suggestion."""
    if risk_band not in {"Low", "Medium", "High"}:
        raise ValueError(f"Unknown risk band: {risk_band}")
    if risk_band == "High":
        if order["payment_method"] == "COD":
            return "Confirm the COD order by phone before dispatch."
        if (
            order["product_category"] == "Fashion"
            or order["size_or_variant_issue_flag"] == 1
        ):
            return "Send a size/variant guide and offer an exchange option."
        return "Run a pre-dispatch quality check and offer an exchange option."
    if risk_band == "Medium":
        if order["payment_method"] == "COD":
            return "Confirm the COD order and delivery details before dispatch."
        if (
            order["product_category"] == "Fashion"
            or order["size_or_variant_issue_flag"] == 1
        ):
            return "Send a size/variant guide before dispatch."
        return "Check the seller's item and delivery details before dispatch."
    return "Use standard fulfillment and provide clear delivery and product information."
