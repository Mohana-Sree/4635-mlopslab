
# ============================================================
# TASK 3 - PREFECT WORKFLOW ORCHESTRATION
# ============================================================

import os
import joblib

from prefect import task, flow

from common import (
    load_data,
    prepare_data,
    split_data,
    get_models,
    train_model,
    evaluate_model
)


# 1. DATA LOADING TASK
@task
def data_loading():

    df = load_data()

    print("Dataset Loaded Successfully")
    print("Dataset Shape:", df.shape)

    return df


# 2. PREPROCESSING TASK
@task
def data_preprocessing(df):

    X, y, preprocessor, label_encoder = prepare_data(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    print("Data Preprocessing Completed")

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
        label_encoder
    )


# 3. MODEL TRAINING TASK
@task
def model_training(data):

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
        label_encoder
    ) = data

    models = get_models()

    trained_models = {}

    for name, model in models.items():

        pipeline = train_model(
            X_train,
            y_train,
            preprocessor,
            model
        )

        trained_models[name] = pipeline

        print(name, "Training Completed")

    return trained_models, X_test, y_test, label_encoder


# 4. MODEL EVALUATION TASK
@task
def model_evaluation(data):

    trained_models, X_test, y_test, label_encoder = data

    results = {}

    for name, model in trained_models.items():

        predictions, metrics = evaluate_model(
            model,
            X_test,
            y_test
        )

        results[name] = metrics

        print("\nModel:", name)
        print("Metrics:", metrics)

    # Select best model based on macro F1
    best_name = max(
        results,
        key=lambda name: results[name]["macro_f1"]
    )

    best_model = trained_models[best_name]

    # Save artifacts
    os.makedirs("outputs", exist_ok=True)

    joblib.dump(best_model, "solar_model.joblib")

    joblib.dump(label_encoder, "label_encoder.joblib")

    print("\nBest Model:", best_name)

    print("Model Saved Successfully")

    return results


# 5. MAIN PREFECT FLOW
@flow(name="Solar-Power-Classification-Pipeline")
def solar_pipeline():

    df = data_loading()

    processed_data = data_preprocessing(df)

    trained_data = model_training(processed_data)

    results = model_evaluation(trained_data)

    print("\n========== PIPELINE COMPLETED ==========")

    print(results)

    return results


if __name__ == "__main__":

    solar_pipeline()
