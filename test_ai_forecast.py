import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from ai_forecast import evaluate, feature_row, fit_predict, load_favorita, metrics, validate

def example():
    rng = np.random.default_rng(5)
    t = np.arange(224)
    return pd.DataFrame({"date": pd.date_range("2024-01-01", periods=len(t)),
                         "units": 50 + 10*np.sin(t*2*np.pi/7) + rng.normal(0, 2, len(t))})

class ForecastTests(unittest.TestCase):
    def test_future_labels_cannot_change_selection(self):
        data = example()
        original = evaluate(data)
        data.loc[data.index[-28:], "units"] += 1000
        changed = evaluate(data)
        self.assertEqual(original["mean_validation_MAE"], changed["mean_validation_MAE"])
        self.assertEqual(original["selected_model"], changed["selected_model"])
        self.assertNotEqual(original["test_metrics"], changed["test_metrics"])

    def test_features_and_recursive_prediction(self):
        data = validate(example())
        row = feature_row(data.date.iloc[28], data.units.iloc[:28].to_numpy())
        self.assertEqual(row[4], data.units.iloc[27])
        self.assertEqual(row[5], data.units.iloc[21])
        for name in ("random_forest", "gradient_boosting", "seasonal_naive"):
            pred = fit_predict(data, 28, name)
            self.assertEqual(len(pred), 28)
            self.assertTrue(np.isfinite(pred).all() and (pred >= 0).all())

    def test_invalid_dates_and_sales(self):
        data = example()
        with self.assertRaises(ValueError):
            validate(data.drop(index=3))
        with self.assertRaises(ValueError):
            validate(pd.concat([data, data.iloc[:1]]))
        data.loc[0, "units"] = -1
        with self.assertRaises(ValueError):
            validate(data)

    def test_zero_wape_is_undefined(self):
        self.assertIsNone(metrics(np.zeros(5), np.ones(5))["WAPE"])

    def test_favorita_adapter(self):
        data = example().rename(columns={"units": "sales"})
        data["store_nbr"] = 1
        data["family"] = "GROCERY I"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "train.csv"
            data.to_csv(path, index=False)
            loaded = load_favorita(path, 1, "GROCERY I")
            self.assertEqual(len(loaded), len(data))

if __name__ == "__main__":
    unittest.main()
