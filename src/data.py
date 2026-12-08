"""Generate and validate the synthetic e-commerce orders dataset."""

from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_SEED = 42
ORDER_COUNT = 8_000
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "orders.csv"


def generate_orders(
    order_count: int = ORDER_COUNT, random_seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """Create reproducible order records with realistic return-risk signals."""
    rng = np.random.default_rng(random_seed)
    customer_count = max(1, order_count * 2 // 5)

    customer_indexes = rng.integers(0, customer_count, size=order_count)
    customer_ids = np.array(
        [f"CUST-{index + 1:05d}" for index in customer_indexes]
    )
    past_orders = rng.integers(1, 21, size=order_count)
    customer_return_propensity = rng.beta(1.5, 8.0, size=customer_count)
    past_returns = rng.binomial(
        past_orders, customer_return_propensity[customer_indexes]
    )

    categories = rng.choice(
        ["Fashion", "Electronics", "Home", "Beauty", "Sports"],
        size=order_count,
        p=[0.34, 0.22, 0.18, 0.14, 0.12],
    )
    category_price_base = {
        "Fashion": 1.0,
        "Electronics": 2.8,
        "Home": 1.8,
        "Beauty": 0.8,
        "Sports": 1.4,
    }
    product_price = np.array(
        [
            rng.lognormal(mean=4.2 + np.log(category_price_base[category]), sigma=0.55)
            for category in categories
        ]
    ).clip(100, 25_000)
    discount_band = rng.choice([0, 1, 2], size=order_count, p=[0.55, 0.35, 0.10])
    discount_minimum = np.choose(discount_band, [0, 15, 35])
    discount_range = np.choose(discount_band, [15, 20, 20])
    discount_pct = np.round(
        discount_minimum + rng.random(order_count) * discount_range, 1
    )
    quantity = rng.choice([1, 2, 3, 4], size=order_count, p=[0.68, 0.22, 0.07, 0.03])
    payment_method = rng.choice(
        ["COD", "UPI", "Card"], size=order_count, p=[0.38, 0.34, 0.28]
    )
    delivery_days = rng.choice(
        np.arange(1, 13),
        size=order_count,
        p=[0.06, 0.12, 0.20, 0.20, 0.15, 0.10, 0.07, 0.04, 0.025, 0.015, 0.01, 0.01],
    )
    product_rating = np.round(rng.uniform(2.5, 5.0, size=order_count), 1)
    size_or_variant_issue = rng.binomial(1, 0.12, size=order_count)
    city_tier = rng.choice(
        ["Tier 1", "Tier 2", "Tier 3"], size=order_count, p=[0.36, 0.39, 0.25]
    )

    past_return_rate = past_returns / past_orders
    log_odds = (
        -2.35
        + 0.55 * (categories == "Fashion")
        + 0.50 * (payment_method == "COD")
        + 0.65 * (discount_pct >= 25)
        + 0.12 * np.maximum(delivery_days - 3, 0)
        + 1.25 * past_return_rate
        + 0.55 * (product_rating < 3.5)
        + 0.85 * size_or_variant_issue
        + 0.18 * (city_tier == "Tier 3")
    )
    return_probability = 1 / (1 + np.exp(-log_odds))
    is_returned = rng.binomial(1, return_probability)

    order_dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(
        rng.integers(0, 365, size=order_count), unit="D"
    )
    data = {
        "order_id": [f"ORD-{index + 1:06d}" for index in range(order_count)],
        "order_date": order_dates,
        "customer_id": customer_ids,
        "product_category": categories,
        "product_price": np.round(product_price, 2),
        "discount_pct": discount_pct,
        "quantity": quantity,
        "payment_method": payment_method,
        "delivery_days": delivery_days,
        "customer_past_orders": past_orders,
        "customer_past_returns": past_returns,
        "product_rating": product_rating,
        "size_or_variant_issue_flag": size_or_variant_issue,
        "city_tier": city_tier,
        "seller_id": [
            f"SELLER-{index:03d}"
            for index in rng.integers(1, 101, size=order_count)
        ],
        "is_returned": is_returned,
    }
    return pd.DataFrame(data).sort_values("order_date").reset_index(drop=True)


def check_orders(data: pd.DataFrame) -> dict[str, object]:
    """Return basic quality checks without modifying the input data."""
    return {
        "row_count": len(data),
        "column_count": len(data.columns),
        "missing_values_by_column": data.isna().sum().to_dict(),
        "duplicate_order_ids": int(data["order_id"].duplicated().sum()),
        "duplicate_rows": int(data.duplicated().sum()),
    }


def save_orders(data: pd.DataFrame, output_path: Path = DATA_PATH) -> None:
    """Save orders as a CSV, creating the destination folder when needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False, date_format="%Y-%m-%d")


if __name__ == "__main__":
    orders = generate_orders()
    save_orders(orders)
    checks = check_orders(orders)
    print(f"Saved {checks['row_count']:,} orders to {DATA_PATH}")
    print(f"Return rate: {orders['is_returned'].mean():.1%}")
    print(f"Duplicate rows: {checks['duplicate_rows']}")
    print(f"Missing values: {sum(checks['missing_values_by_column'].values())}")
