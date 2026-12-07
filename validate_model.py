
# ============================================================
# MODEL PERFORMANCE VALIDATION
# ============================================================

import os

from common import (
    load_data,
    prepare_data,
    split_data,
    get_models,
    train_model,
    evaluate_model
)

# Minimum acceptable macro F1
THRESHOLD = float(os.getenv("MIN_MACRO_F1", "0.70"))

# Load actual dataset
df = load_data()

X, y, preprocessor, encoder = prepare_data(df)

X_train, X_test, y_train, y_test = split_data(X, y)

# Train Random Forest
model = get_models()["Random Forest"]

trained_model = train_model(
    X_train,
    y_train,
    preprocessor,
    model
)

# Evaluate
predictions, metrics = evaluate_model(
    trained_model,
    X_test,
    y_test
)

print("\nActual Dataset Performance:")
print(metrics)

# Validate performance
if metrics["macro_f1"] < THRESHOLD:

    raise ValueError(
        f"Model failed! Macro F1: {metrics['macro_f1']:.4f}, "
        f"Required: {THRESHOLD:.4f}"
    )

print("\nMODEL PERFORMANCE VALIDATION PASSED")
