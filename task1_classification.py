
# ============================================================
# TASK 1 - SOLAR POWER OUTPUT CLASSIFICATION
# EDA + PREPROCESSING + MODEL TRAINING + EVALUATION
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report

from common import (
    load_data,
    prepare_data,
    split_data,
    get_models,
    train_model,
    evaluate_model
)

os.makedirs("outputs", exist_ok=True)

# 1. LOAD DATASET
df = load_data()

print("\n========== DATASET INFORMATION ==========")

print("\nFirst Five Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nStatistical Summary:")
print(df.describe(include="all"))

# 2. MISSING VALUES
print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())

print("Total Missing Values:", df.isnull().sum().sum())

# 3. DUPLICATES
print("\n========== DUPLICATES ==========")

print("Duplicate Records:", df.duplicated().sum())

# 4. TARGET DISTRIBUTION
print("\n========== TARGET DISTRIBUTION ==========")

print(df["power_output_category"].value_counts())

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="power_output_category",
    order=["low", "medium", "high"]
)

plt.title("Solar Power Output Distribution")
plt.xlabel("Power Output Category")
plt.ylabel("Count")

plt.tight_layout()
plt.savefig("outputs/eda_distribution.png")
plt.show()

# 5. RELATIONSHIP BETWEEN IRRADIANCE AND OUTPUT

plt.figure(figsize=(7, 5))

sns.boxplot(
    data=df,
    x="power_output_category",
    y="solar_irradiance_wm2",
    order=["low", "medium", "high"]
)

plt.title("Solar Irradiance vs Power Output")
plt.xlabel("Power Output Category")
plt.ylabel("Solar Irradiance (W/m2)")

plt.tight_layout()
plt.savefig("outputs/irradiance_boxplot.png")
plt.show()

# 6. SEPARATE FEATURES AND TARGET
X, y, preprocessor, label_encoder = prepare_data(df)

print("\nFeatures:", X.columns.tolist())

print("\nTarget Classes:", label_encoder.classes_)

# 7. SPLIT DATASET
X_train, X_test, y_train, y_test = split_data(X, y)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# 8. DEFINE MODELS
models = get_models()

results = {}
trained_models = {}

# 9. TRAIN AND EVALUATE
for name, model in models.items():

    print("\n====================================")
    print("MODEL:", name)
    print("====================================")

    trained = train_model(
        X_train,
        y_train,
        preprocessor,
        model
    )

    predictions, metrics = evaluate_model(
        trained,
        X_test,
        y_test
    )

    trained_models[name] = trained
    results[name] = metrics

    print("\nAccuracy:", round(metrics["accuracy"], 4))
    print("Macro Precision:", round(metrics["macro_precision"], 4))
    print("Macro Recall:", round(metrics["macro_recall"], 4))
    print("Macro F1:", round(metrics["macro_f1"], 4))

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        predictions,
        labels=np.arange(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        zero_division=0
    ))

    # 10. CONFUSION MATRIX
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(len(label_encoder.classes_))
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_
    )

    plt.title("Confusion Matrix - " + name)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        f"outputs/{filename}_confusion_matrix.png"
    )

    plt.show()

# 11. MODEL COMPARISON
results_df = pd.DataFrame(results).T

print("\n========== MODEL COMPARISON ==========")

print(results_df.round(4))

results_df.to_csv("outputs/model_comparison.csv")

# 12. SELECT BEST MODEL
best_name = results_df["macro_f1"].idxmax()

best_model = trained_models[best_name]

print("\nBest Model:", best_name)

print(
    "Best Macro F1:",
    round(results_df.loc[best_name, "macro_f1"], 4)
)

# 13. SAVE MODEL AND ENCODER
joblib.dump(best_model, "solar_model.joblib")

joblib.dump(label_encoder, "label_encoder.joblib")

print("\nBest model saved successfully!")
print("solar_model.joblib")
print("label_encoder.joblib")

print("\n========== TASK 1 COMPLETED ==========")
