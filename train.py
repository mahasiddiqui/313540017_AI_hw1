import pandas as pd
import numpy as np
import os

from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report

# -------- paths --------
data_folder = r"C:\Users\matsi\OneDrive\Desktop\313540017_hw1\dataset"
input_file = os.path.join(data_folder, "BTCUSDT_final_ml_dataset.csv")

# -------- load data --------
df = pd.read_csv(input_file)

# -------- select features --------
feature_cols = [
    "return_1m",
    "return_3m",
    "return_5m",
    "volatility_5m",
    "macd",
    "macd_signal",
    "macd_hist",
    "obv",
    "adx",
    "volume",
    "num_trades",
    "quote_asset_volume",
    "taker_buy_base_volume",
    "taker_buy_quote_volume"
]

X = df[feature_cols]
y = df["label"]

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Label counts:\n", y.value_counts())

# -------- cross-validation setup --------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

# -------- model 1: logistic regression --------
logreg_model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000, random_state=42))
])

logreg_scores = cross_validate(
    logreg_model, X, y,
    cv=cv,
    scoring=scoring,
    return_train_score=False
)

print("\n===== Logistic Regression =====")
for metric in scoring.keys():
    values = logreg_scores[f"test_{metric}"]
    print(f"{metric}: {values.mean():.4f} ± {values.std():.4f}")

# confusion matrix using cross-validated predictions
logreg_preds = cross_val_predict(logreg_model, X, y, cv=cv)
print("\nLogistic Regression Confusion Matrix:")
print(confusion_matrix(y, logreg_preds))
print("\nLogistic Regression Classification Report:")
print(classification_report(y, logreg_preds, digits=4))

# -------- model 2: random forest --------
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

rf_scores = cross_validate(
    rf_model, X, y,
    cv=cv,
    scoring=scoring,
    return_train_score=False
)

print("\n===== Random Forest =====")
for metric in scoring.keys():
    values = rf_scores[f"test_{metric}"]
    print(f"{metric}: {values.mean():.4f} ± {values.std():.4f}")

rf_preds = cross_val_predict(rf_model, X, y, cv=cv)
print("\nRandom Forest Confusion Matrix:")
print(confusion_matrix(y, rf_preds))
print("\nRandom Forest Classification Report:")
print(classification_report(y, rf_preds, digits=4))