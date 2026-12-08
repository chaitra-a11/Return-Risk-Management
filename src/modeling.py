"""Train, compare, and persist the syllabus-approved classification models."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_features,
)


RANDOM_SEED = 42
TEST_SIZE = 0.2
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "return_risk_model.pkl"


def create_preprocessor() -> ColumnTransformer:
    """Scale numeric columns and one-hot encode categorical columns."""
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def create_models() -> dict[str, object]:
    """Return class-weighted estimators limited to the approved model set."""
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1_000, random_state=RANDOM_SEED
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", max_depth=10, random_state=RANDOM_SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            max_depth=12,
            min_samples_leaf=3,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }


def get_feature_importance(model: Pipeline) -> pd.DataFrame:
    """Return ranked model importance or absolute logistic coefficients."""
    classifier = model.named_steps["classifier"]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    if hasattr(classifier, "feature_importances_"):
        importance = classifier.feature_importances_
        effects = ["model split importance"] * len(importance)
        reading = "importance"
    else:
        coefficients = classifier.coef_[0]
        importance = np.abs(coefficients)
        effects = [
            "raises estimated risk" if coefficient > 0 else "lowers estimated risk"
            for coefficient in coefficients
        ]
        reading = "absolute coefficient"

    return (
        pd.DataFrame(
            {"feature": feature_names, "importance": importance, "effect": effects}
        )
        .assign(
            feature=lambda frame: frame["feature"]
            .str.replace("numeric__", "", regex=False)
            .str.replace("categorical__", "", regex=False),
            reading=reading,
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def train_and_evaluate(
    orders: pd.DataFrame, model_path: Path = MODEL_PATH
) -> dict[str, object]:
    """Train the three classifiers, compare held-out metrics, and save the winner."""
    features = build_features(orders)
    target = orders[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=target,
    )

    fitted_models: dict[str, Pipeline] = {}
    metric_rows = []
    predictions: dict[str, dict[str, object]] = {}
    for model_name, classifier in create_models().items():
        pipeline = Pipeline(
            [
                ("preprocessor", create_preprocessor()),
                ("classifier", classifier),
            ]
        )
        pipeline.fit(x_train, y_train)
        predicted = pipeline.predict(x_test)
        probabilities = pipeline.predict_proba(x_test)[:, 1]
        fitted_models[model_name] = pipeline
        metric_rows.append(
            {
                "model": model_name,
                "accuracy": accuracy_score(y_test, predicted),
                "precision": precision_score(y_test, predicted, zero_division=0),
                "recall": recall_score(y_test, predicted, zero_division=0),
                "f1": f1_score(y_test, predicted, zero_division=0),
                "roc_auc": roc_auc_score(y_test, probabilities),
            }
        )
        false_positive, true_positive, thresholds = roc_curve(y_test, probabilities)
        predictions[model_name] = {
            "predicted": predicted,
            "probabilities": probabilities,
            "confusion_matrix": confusion_matrix(y_test, predicted),
            "roc_curve": (false_positive, true_positive, thresholds),
        }

    metrics = pd.DataFrame(metric_rows).sort_values(
        ["f1", "roc_auc"], ascending=False
    ).reset_index(drop=True)
    best_model_name = metrics.iloc[0]["model"]
    best_model = fitted_models[best_model_name]
    feature_importance = get_feature_importance(best_model)
    bundle = {
        "model": best_model,
        "model_name": best_model_name,
        "metrics": metrics,
        "feature_importance": feature_importance,
        "test_target": y_test.to_numpy(),
        "test_predictions": predictions,
        "feature_columns": FEATURE_COLUMNS,
        "test_size": TEST_SIZE,
        "random_seed": RANDOM_SEED,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as model_file:
        pickle.dump(bundle, model_file)
    return bundle


if __name__ == "__main__":
    data_path = Path(__file__).resolve().parents[1] / "data" / "orders.csv"
    orders = pd.read_csv(data_path, parse_dates=["order_date"])
    results = train_and_evaluate(orders)
    print(f"Selected model: {results['model_name']}")
    print(results["metrics"].to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved model bundle to {MODEL_PATH}")
