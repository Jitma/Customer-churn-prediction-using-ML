# Customer Churn Prediction

Predict whether a telecom customer will churn using the [IBM Telco Customer Churn sample dataset](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv). The notebook walks through the data and calls the same training code as the command line.

## Run locally

Use Python 3.12, from the repository root. Download the CSV from the dataset link above and save it as `data/Telco-Customer-Churn.csv`, or pass the path to a downloaded copy.

```bash
python -m venv .venv
# Activate the environment for your shell, then:
python -m pip install -r requirements.txt
python train.py --csv data/Telco-Customer-Churn.csv
python -m unittest discover -s tests -v
```

The default run compares a majority-class baseline, logistic regression, and random forest. To also evaluate XGBoost and the Keras neural network, install `requirements-full.txt` and run the same command with `--full`. The extra dependencies are substantially larger.

To use the notebook, open `Copy of projectml.ipynb` from the repo root and run the cells with the same environment. In Colab, clone the checkout into the runtime and make it the working directory first; opening the notebook alone does not download `train.py`. Edit `CSV` if the file lives elsewhere and set `FULL = True` to include both optional models.

## Evaluation

1. Split the 7,043 rows into stratified train (4,507), validation (1,127), and test (1,409) sets using seed 42. Exclude the customer ID from modeling.
2. Fit the median imputer, scaler, and categorical encoder on training data only. Unseen categories are handled without refitting. Treat blank total charges as missing.
3. Choose the model with the highest validation F1 for churn, breaking ties by churn recall. Refit that model and its preprocessor on train plus validation. Use the test partition only to report its final performance.

### Reference run

Full run on Python 3.12, pandas 2.2.3, scikit-learn 1.8.0, XGBoost 3.4.1, and TensorFlow 2.22.0 (CPU). Results can vary with dependency versions.

| Evaluation | Model | Accuracy | Churn precision | Churn recall | Churn F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation | Majority-class baseline | 73.5% | 0.000 | 0.000 | 0.000 |
| Validation | Logistic regression | 81.6% | 0.697 | 0.545 | 0.612 |
| Validation | Random forest | 79.4% | 0.648 | 0.492 | 0.559 |
| Validation | XGBoost | 78.0% | 0.607 | 0.485 | 0.539 |
| Validation | Keras neural network | 81.3% | 0.704 | 0.508 | 0.590 |
| Held-out test | Logistic regression | 80.6% | 0.657 | 0.559 | 0.604 |

The majority baseline never flags a churner despite its accuracy. The selected model detects 209 of 374 actual churners in the test set.

## Outputs

`artifacts/metrics.json` contains validation results, test metrics, split sizes, and the chosen model. A scikit-learn/XGBoost winner is exported as one `churn_pipeline.joblib`, including preprocessing. A Keras winner is exported as `model.keras` plus `preprocessing.joblib`. Each run verifies that a reloaded model produces the same test predictions. Only load artifacts you trust, using the same dependency versions. The source CSV and generated artifacts are not committed.
