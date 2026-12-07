
# ============================================================
# TASK 2 - MLFLOW EXPERIMENT TRACKING
# SOLAR POWER OUTPUT CLASSIFICATION
# ============================================================

import mlflow
import mlflow.sklearn
import pandas as pd
import joblib
import os

from common import (
    load_data,
    prepare_data,
    split_data,
    get_models,
    train_model,
    evaluate_model
)

# 1. CREATE OUTPUT DIRECTORY
os.makedirs("outputs", exist_ok=True)

# 2. LOAD DATASET
df = load_data()

X, y, preprocessor, label_encoder = prepare_data(df)

X_train, X_test, y_train, y_test = split_data(X, y)

# 3. SET MLFLOW EXPERIMENT
mlflow.set_experiment("Solar_Power_Classification")

results = {}
trained_models = {}

# 4. RUN EXPERIMENTS
for name, model in get_models().items():

    print("\n================================")
    print("Running Experiment:", name)
    print("================================")

    with mlflow.start_run(run_name=name):

        # Train model
        pipeline = train_model(
            X_train,
            y_train,
            preprocessor,
            model
        )

        # Evaluate model
        predictions, metrics = evaluate_model(
            pipeline,
            X_test,
            y_test
        )

        # 5. LOG PARAMETERS
        mlflow.log_params(model.get_params())

        # 6. LOG METRICS
        mlflow.log_metrics(metrics)

        # 7. LOG MODEL ARTIFACT
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="solar_model",
            skops_trusted_types=[
            "numpy.dtype",
            "sklearn.tree._tree.Tree"])

        # Store results
        results[name] = metrics
        trained_models[name] = pipeline

        print("\nModel Parameters Logged")
        print("Evaluation Metrics:", metrics)
        print("Model Artifact Logged Successfully")


# 8. COMPARE EXPERIMENTS
results_df = pd.DataFrame(results).T

print("\n========== MODEL COMPARISON ==========")

print(results_df.round(4))

# Save comparison results
results_df.to_csv("outputs/mlflow_comparison.csv")


# 9. SELECT BEST MODEL
best_name = results_df["macro_f1"].idxmax()

best_model = trained_models[best_name]

print("\nBest Model:", best_name)

print(
    "Best Macro F1:",
    round(results_df.loc[best_name, "macro_f1"], 4)
)


# 10. SAVE BEST MODEL
joblib.dump(best_model, "solar_model.joblib")

joblib.dump(label_encoder, "label_encoder.joblib")

print("\nBest Model Saved Successfully")

print("solar_model.joblib")
print("label_encoder.joblib")


# 11. COMPLETION
print("\n================================")
print("MLFLOW EXPERIMENT COMPLETED")
print("================================")
