"""Train and evaluate churn models without using held-out data during training."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL
SEED = 42


def normalize_features(df):
    """Normalize input types without learning anything from the data."""
    missing = sorted(set(FEATURES) - set(df.columns))
    if missing:
        raise ValueError(f"Missing Telco columns: {', '.join(missing)}")
    x = df[FEATURES].copy()
    for col in NUMERIC:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    for col in CATEGORICAL:
        values = x[col].astype("string").str.strip().replace("", pd.NA)
        x[col] = values.astype(object).where(values.notna(), np.nan)
    return x


def split_data(x, y):
    # 64% train, 16% validation, 20% test (approximately after rounding).
    x_dev, x_test, y_dev, y_test = train_test_split(
        x, y, test_size=0.20, stratify=y, random_state=SEED
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_dev, y_dev, test_size=0.20, stratify=y_dev, random_state=SEED
    )
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def make_preprocessor():
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ])


def metrics(y, pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", pos_label=1, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "churn_precision": float(precision),
        "churn_recall": float(recall),
        "churn_f1": float(f1),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def model_factories(full):
    models = {
        "majority_baseline": lambda: DummyClassifier(strategy="most_frequent"),
        "logistic_regression": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=200, random_state=SEED, n_jobs=-1
        ),
    }
    if full:
        from xgboost import XGBClassifier

        models["xgboost"] = lambda: XGBClassifier(
            eval_metric="logloss", random_state=SEED, n_jobs=2
        )
        models["keras_ann"] = None
    return models


def fit_model(name, factory, x, y):
    pre = make_preprocessor()
    if name != "keras_ann":
        return Pipeline([("preprocess", pre), ("model", factory())]).fit(x, y)

    from tensorflow import keras

    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    z = pre.fit_transform(x).astype("float32")
    model = keras.Sequential([
        keras.Input(shape=(z.shape[1],)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    # Use a fixed training budget so the validation set only ranks candidates.
    model.fit(z, y.to_numpy(), epochs=20, batch_size=64, verbose=0)
    return pre, model


def predict(fitted, x):
    if isinstance(fitted, tuple):
        pre, model = fitted
        z = pre.transform(x).astype("float32")
        return (model(z, training=False).numpy().ravel() >= 0.5).astype(int)
    return fitted.predict(x)


def save_model(fitted, output_dir):
    if isinstance(fitted, tuple):
        pre, model = fitted
        joblib.dump(pre, output_dir / "preprocessing.joblib")
        model.save(output_dir / "model.keras")
        return {"format": "keras", "model": "model.keras", "preprocessing": "preprocessing.joblib"}

    joblib.dump(fitted, output_dir / "churn_pipeline.joblib")
    return {"format": "joblib", "model": "churn_pipeline.joblib"}


def load_model(output_dir, artifacts):
    """Load only model outputs you created or obtained from a trusted source."""
    if artifacts["format"] == "keras":
        from tensorflow import keras

        pre = joblib.load(output_dir / artifacts["preprocessing"])
        return pre, keras.models.load_model(output_dir / artifacts["model"])
    return joblib.load(output_dir / artifacts["model"])


def train(csv_path, output_dir, full=False):
    df = pd.read_csv(csv_path)
    x = normalize_features(df)
    if "Churn" not in df:
        raise ValueError("The training CSV must contain a Churn column.")
    y = df["Churn"].astype("string").str.strip().map({"No": 0, "Yes": 1})
    if y.isna().any() or y.nunique() != 2:
        raise ValueError("Churn must contain both Yes and No, with no other or missing values.")
    y = y.astype(int)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = split_data(x, y)
    factories = model_factories(full)
    validation = {}
    for name, factory in factories.items():
        fitted = fit_model(name, factory, x_train, y_train)
        validation[name] = metrics(y_val, predict(fitted, x_val))
    # The test partition is never used to choose a model or adjust a threshold.
    winner = max(
        (name for name in factories if name != "majority_baseline"),
        key=lambda name: (validation[name]["churn_f1"], validation[name]["churn_recall"]),
    )
    x_dev = pd.concat([x_train, x_val]).sort_index()
    y_dev = y.loc[x_dev.index]
    fitted = fit_model(winner, factories[winner], x_dev, y_dev)
    preds = predict(fitted, x_test)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = save_model(fitted, output_dir)
    np.testing.assert_array_equal(preds, predict(load_model(output_dir, artifacts), x_test))
    report = {
        "dataset_rows": len(df),
        "split_rows": {"train": len(x_train), "validation": len(x_val), "test": len(x_test)},
        "seed": SEED,
        "selection": "highest validation churn F1, then churn recall",
        "validation": validation,
        "selected_model": winner,
        "test": metrics(y_test, preds),
        "artifacts": artifacts,
    }
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path, help="IBM Telco Customer Churn CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--full", action="store_true", help="Also compare XGBoost and Keras")
    args = parser.parse_args()
    print(json.dumps(train(args.csv, args.output_dir, full=args.full), indent=2))


if __name__ == "__main__":
    main()
