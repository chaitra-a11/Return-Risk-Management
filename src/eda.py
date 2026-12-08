"""Exploratory analysis charts and business takeaways."""

import pandas as pd
import plotly.express as px


CHART_COLORS = ["#2A9D8F", "#E76F51", "#457B9D", "#E9C46A", "#6D597A"]


def build_eda_charts(orders: pd.DataFrame) -> dict[str, tuple[object, str]]:
    """Build interactive return-rate charts paired with plain-language insights."""
    data = orders.copy()
    data["return_rate"] = data["is_returned"]
    data["discount_band"] = pd.cut(
        data["discount_pct"],
        bins=[-0.1, 10, 25, 40, 100],
        labels=["Under 10%", "10-25%", "25-40%", "Over 40%"],
    )
    data["past_return_rate"] = (
        data["customer_past_returns"] / data["customer_past_orders"]
    )
    data["customer_history_band"] = pd.cut(
        data["past_return_rate"],
        bins=[-0.01, 0, 0.2, 0.4, 1],
        labels=["No prior returns", "1-20%", "21-40%", "Over 40%"],
    )

    charts: dict[str, tuple[object, str]] = {}
    chart_specs = [
        ("product_category", "Return rate by product category"),
        ("payment_method", "Return rate by payment method"),
        ("discount_band", "Return rate by discount band"),
        ("delivery_days", "Return rate by delivery time"),
        ("city_tier", "Return rate by city tier"),
        ("customer_history_band", "Return rate by customer history"),
    ]

    for column, title in chart_specs:
        summary = (
            data.groupby(column, observed=False)["return_rate"]
            .mean()
            .mul(100)
            .rename("Return rate (%)")
            .reset_index()
        )
        summary[column] = summary[column].astype(str)
        summary = summary[summary[column] != "nan"]
        highest = summary.loc[summary["Return rate (%)"].idxmax()]
        lowest = summary.loc[summary["Return rate (%)"].idxmin()]
        insight = (
            f"{highest[column]} has the highest return rate "
            f"({highest['Return rate (%)']:.1f}%), versus "
            f"{lowest['Return rate (%)']:.1f}% for {lowest[column]}."
        )
        figure = px.bar(
            summary,
            x=column,
            y="Return rate (%)",
            title=title,
            color=column,
            color_discrete_sequence=CHART_COLORS,
            text_auto=".1f",
        )
        figure.update_layout(
            xaxis_title=column.replace("_", " ").title(),
            yaxis_title="Returned orders (%)",
            showlegend=False,
            template="simple_white",
            font={"family": "Arial, sans-serif", "color": "#526779"},
            title_font={"color": "#172b3b", "size": 17},
            margin={"l": 24, "r": 18, "t": 54, "b": 24},
        )
        figure.update_traces(texttemplate="%{y:.1f}%", textposition="outside")
        charts[title] = (figure, insight)

    numeric_columns = [
        "product_price",
        "discount_pct",
        "quantity",
        "delivery_days",
        "customer_past_orders",
        "customer_past_returns",
        "product_rating",
        "size_or_variant_issue_flag",
        "is_returned",
    ]
    correlation = data[numeric_columns].corr()
    correlation_figure = px.imshow(
        correlation,
        text_auto=".2f",
        zmin=-1,
        zmax=1,
        color_continuous_scale="RdBu_r",
        title="Correlation heatmap of numeric fields",
        labels={"color": "Correlation"},
        aspect="auto",
    )
    correlation_figure.update_layout(
        xaxis_title="Numeric fields",
        yaxis_title="Numeric fields",
        font={"family": "Arial, sans-serif", "color": "#526779"},
        title_font={"color": "#172b3b", "size": 17},
        margin={"l": 24, "r": 18, "t": 54, "b": 24},
    )
    target_correlations = correlation["is_returned"].drop("is_returned")
    strongest = target_correlations.abs().idxmax()
    charts["Correlation heatmap"] = (
        correlation_figure,
        f"{strongest.replace('_', ' ').title()} has the strongest linear "
        f"relationship with returns in this dataset "
        f"(correlation {target_correlations[strongest]:.2f}); correlation "
        "describes association, not causation.",
    )
    return charts
