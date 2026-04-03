import pandas as pd
import os

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# -------- paths --------
data_folder = r"C:\Users\matsi\OneDrive\Desktop\313540017_hw1\dataset"
input_file = os.path.join(data_folder, "BTCUSDT_final_ml_dataset.csv")
output_file = os.path.join(data_folder, "experiment_pca_results.csv")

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

print("Dataset shape:", X.shape)
print("Label counts:\n", y.value_counts())

# -------- models / settings --------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

# Compare without PCA vs with PCA
# n_components=0.95 means keep enough principal components to explain 95% variance
setups = {
    "No PCA + Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, random_state=42))
    ]),
    "PCA(95%) + Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95)),
        ("clf", LogisticRegression(max_iter=2000, random_state=42))
    ]),
    "No PCA + Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ),
    "PCA(95%) + Random Forest": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95)),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        ))
    ])
}

results = []

for setup_name, model in setups.items():
    print(f"\n===== {setup_name} =====")

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1
    )

    row = {
        "setup": setup_name,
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