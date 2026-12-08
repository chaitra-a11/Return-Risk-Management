"""Sanity checks for the return-risk capstone."""

import pickle
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data import check_orders, generate_orders
from src.features import EXCLUDED_COLUMNS, FEATURE_COLUMNS, build_features
from src.modeling import train_and_evaluate
from src.risk import assign_risk_band


class ProjectSanityTests(unittest.TestCase):
    def test_synthetic_data_is_reproducible_and_clean(self) -> None:
        first = generate_orders(order_count=100, random_seed=7)
        second = generate_orders(order_count=100, random_seed=7)
        pd.testing.assert_frame_equal(first, second)
        checks = check_orders(first)
        self.assertEqual(checks["row_count"], 100)
        self.assertEqual(checks["duplicate_rows"], 0)
        self.assertEqual(checks["duplicate_order_ids"], 0)
        self.assertEqual(sum(checks["missing_values_by_column"].values()), 0)

    def test_features_exclude_identifiers_and_current_target(self) -> None:
        orders = generate_orders(order_count=200, random_seed=11)
        features = build_features(orders)
        self.assertEqual(list(features.columns), FEATURE_COLUMNS)
        self.assertTrue(set(EXCLUDED_COLUMNS).isdisjoint(features.columns))
        self.assertTrue(
            {
                "customer_return_rate",
                "high_discount_flag",
                "slow_delivery_flag",
            }.issubset(features.columns)
        )
        self.assertTrue(features["customer_return_rate"].between(0, 1).all())

    def test_risk_band_threshold_boundaries(self) -> None:
        self.assertEqual(assign_risk_band(0.2999), "Low")
        self.assertEqual(assign_risk_band(0.30), "Medium")
        self.assertEqual(assign_risk_band(0.60), "Medium")
        self.assertEqual(assign_risk_band(0.6001), "High")
        with self.assertRaises(ValueError):
            assign_risk_band(0.5, low_threshold=0.7, high_threshold=0.3)

    def test_model_metrics_and_pickle_are_sane(self) -> None:
        orders = generate_orders()
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "return_risk_model.pkl"
            results = train_and_evaluate(orders, model_path=model_path)
            metrics = results["metrics"]

            self.assertEqual(set(metrics["model"]), {
                "Logistic Regression",
                "Decision Tree",
                "Random Forest",
            })
            self.assertEqual(len(results["test_target"]), 1_600)
            self.assertTrue(metrics[["accuracy", "precision", "recall", "f1", "roc_auc"]]
                            .apply(lambda column: column.between(0, 1).all())
                            .all())
            self.assertGreater(metrics.iloc[0]["roc_auc"], 0.55)
            self.assertGreater(metrics.iloc[0]["f1"], 0.35)
            self.assertEqual(results["model_name"], metrics.iloc[0]["model"])
            self.assertTrue(model_path.exists())
            with model_path.open("rb") as model_file:
                saved_results = pickle.load(model_file)
            self.assertEqual(saved_results["model_name"], results["model_name"])


if __name__ == "__main__":
    unittest.main()
