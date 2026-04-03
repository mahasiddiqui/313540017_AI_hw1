import pandas as pd
import os

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# -------- paths --------
data_folder = r"C:\Users\matsi\OneDrive\Desktop\313540017_hw1\dataset"
input_file = os.path.join(data_folder, "BTCUSDT_final_ml_dataset.csv")
output_file = os.path.join(data_folder, "experiment_data_size_results.csv")

# -------- load data --------
df = pd.read_csv(input_file)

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

print("Full dataset shape:", X.shape)
print("Label counts:\n", y.value_counts())

# -------- models --------
logreg_model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000, random_state=42))
])

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

models = {
    "Logistic Regression": logreg_model,
    "Random Forest": rf_model
}

# -------- scoring --------
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

# -------- dataset size experiment --------
fractions = [0.2, 0.5, 1.0]
results = []

for frac in fractions:
    if frac < 1.0:
        sampled_parts = []
        for label_value, group in df.groupby("label"):
            sampled_group = group.sample(frac=frac, random_state=42)
            sampled_parts.append(sampled_group)
        sampled_df = pd.concat(sampled_parts, axis=0).sample(frac=1, random_state=42).reset_index(drop=True)
    else:
        sampled_df = df.copy()

    X_sub = sampled_df[feature_cols]
    y_sub = sampled_df["label"]

    print(f"\n===== Dataset size: {int(frac * 100)}% =====")
    print("Subset shape:", X_sub.shape)
    print("Subset label counts:\n", y_sub.value_counts())

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for model_name, model in models.items():
        scores = cross_validate(
            model,
            X_sub,
            y_sub,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=-1
        )

        row = {
            "dataset_size": f"{int(frac * 100)}%",
            "model": model_name,
            "n_samples": len(sampled_df),
            "accuracy_mean": scores["test_accuracy"].mean(),
            "accuracy_std": scores["test_accuracy"].std(),
            "precision_mean": scores["test_precision"].mean(),
            "precision_std": scores["test_precision"].std(),
            "recall_mean": scores["test_recall"].mean(),
            "recall_std": scores["test_recall"].std(),
            "f1_mean": scores["test_f1"].mean(),
            "f1_std": scores["test_f1"].std(),
            "roc_auc_mean": scores["test_roc_auc"].mean(),
            "roc_auc_std": scores["test_roc_auc"].std()
        }
        results.append(row)

        print(f"\n{model_name}")
        print(f"Accuracy : {row['accuracy_mean']:.4f} ± {row['accuracy_std']:.4f}")
        print(f"Precision: {row['precision_mean']:.4f} ± {row['precision_std']:.4f}")
        print(f"Recall   : {row['recall_mean']:.4f} ± {row['recall_std']:.4f}")
        print(f"F1       : {row['f1_mean']:.4f} ± {row['f1_std']:.4f}")
        print(f"ROC-AUC  : {row['roc_auc_mean']:.4f} ± {row['roc_auc_std']:.4f}")

# -------- save results --------
results_df = pd.DataFrame(results)
results_df.to_csv(output_file, index=False)

print("\nSaved experiment results to:", output_file)
print("\nFinal summary table:")
print(results_df)