"""Model-level feature importance charts and plain-language readings."""

import plotly.express as px
import pandas as pd


def build_feature_importance_figure(
    feature_importance: pd.DataFrame, top_n: int = 15
) -> object:
    """Create a readable bar chart for the highest-ranked model features."""
    top_features = feature_importance.head(top_n).sort_values("importance")
    reading = str(top_features["reading"].iloc[0])
    axis_title = (
        "Absolute logistic coefficient"
        if reading == "absolute coefficient"
        else "Feature importance"
    )
    figure = px.bar(
        top_features,
        x="importance",
        y="feature",
        orientation="h",
        title="Most influential model features",
        color="importance",
        color_continuous_scale="Teal",
        labels={"importance": axis_title, "feature": "Model feature"},
    )
    figure.update_layout(
        xaxis_title=axis_title,
        yaxis_title="Model feature",
        coloraxis_showscale=False,
    )
    return figure


def feature_importance_takeaway(feature_importance: pd.DataFrame) -> str:
    """Explain how to read the selected model's global feature ranking."""
    leading_feature = feature_importance.iloc[0]["feature"].replace("_", " ")
    if feature_importance.iloc[0]["reading"] == "absolute coefficient":
        effect = feature_importance.iloc[0]["effect"]
        return (
            f"{leading_feature.title()} has the largest absolute Logistic "
            f"Regression coefficient and {effect}. Coefficient size indicates "
            "strength, not causation."
        )
    return (
        f"{leading_feature.title()} ranks highest by model importance. "
        "Importance measures how much the model uses a feature, not whether "
        "it raises or lowers risk or causes returns."
    )
