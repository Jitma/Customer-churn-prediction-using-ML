import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from train import (
    CATEGORICAL, NUMERIC, load_model, make_preprocessor, normalize_features,
    predict, split_data, train,
)


def dataset(n=200):
    i = np.arange(n)
    df = pd.DataFrame({col: np.where(i % 2, "B", "A") for col in CATEGORICAL})
    for col in NUMERIC:
        df[col] = i
    df["Churn"] = np.where(i % 4 == 0, "Yes", "No")
    df["customerID"] = [f"id-{j}" for j in i]
    return df


class ChurnTests(unittest.TestCase):
    def test_partitions_separate_and_stratified(self):
        df = dataset()
        parts = split_data(normalize_features(df), df["Churn"].eq("Yes").astype(int))
        self.assertEqual([len(x) for x, _ in parts], [128, 32, 40])
        i, j, k = (set(x.index) for x, _ in parts)
        self.assertFalse(i & j or i & k or j & k)
        self.assertTrue(all(abs(y.mean() - 0.25) < 0.02 for _, y in parts))

    def test_preprocessor_ignores_unseen_categories_and_test_statistics(self):
        df = dataset(20)
        df["TotalCharges"] = df["TotalCharges"].astype(str)
        df.loc[0, "TotalCharges"] = " "
        x = normalize_features(df)
        self.assertNotIn("customerID", x)
        self.assertTrue(pd.isna(x.loc[0, "TotalCharges"]))
        training = x.iloc[:10]
        held_out = x.iloc[10:].copy()
        held_out["TotalCharges"] = 100_000
        held_out["Contract"] = "unseen"
        pre = make_preprocessor().fit(training)
        numeric = pre.named_transformers_["numeric"]
        self.assertEqual(numeric.named_steps["impute"].statistics_[2], 5)
        self.assertEqual(numeric.named_steps["scale"].mean_[2], 5)
        self.assertTrue(np.isfinite(pre.transform(held_out)).all())
        self.assertNotIn("unseen", pre.named_transformers_["categorical"]
                         .named_steps["encode"].categories_[CATEGORICAL.index("Contract")])

    def test_end_to_end_and_reload(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            df = dataset()
            df.to_csv(root / "input.csv", index=False)
            report = train(root / "input.csv", root / "output")
            self.assertEqual(report["dataset_rows"], 200)
            self.assertTrue((root / "output" / "metrics.json").exists())
            self.assertNotEqual(report["selected_model"], "majority_baseline")
            self.assertEqual(report["validation"]["majority_baseline"]["churn_f1"], 0)
            self.assertEqual(sum(map(sum, report["test"]["confusion_matrix"])), 40)
            model = load_model(root / "output", report["artifacts"])
            self.assertEqual(len(predict(model, normalize_features(df.head(2)))), 2)


if __name__ == "__main__":
    unittest.main()
