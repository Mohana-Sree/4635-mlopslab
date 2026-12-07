
# ============================================================
# TASK 4 - AUTOMATED TESTING
# ============================================================

import numpy as np
import pandas as pd

from common import (
    prepare_data,
    split_data,
    get_models,
    train_model,
    evaluate_model
)


# TEST 1: PREPROCESSING
def test_preprocessing():

    data = pd.DataFrame({
        "solar_irradiance_wm2": [500, 600, np.nan, 800, 900, 700],
        "temperature_c": [25, 28, 30, 32, 35, 27],
        "cloud_cover_pct": [20, 30, 40, 10, 5, 25],
        "humidity_pct": [60, 55, 50, 40, 35, 65],
        "wind_speed_kmh": [5, 6, 4, 8, 7, 5],
        "panel_tilt_degrees": [20, 25, 30, 35, 40, 25],
        "power_output_category": [
            "low", "low", "medium",
            "high", "high", "medium"
        ]
    })

    X, y, preprocessor, encoder = prepare_data(data)

    X_train, X_test, y_train, y_test = split_data(X, y)

    processed = preprocessor.fit_transform(X_train)

    assert not np.isnan(processed).any()

    assert processed.shape[1] == 6

    print("Preprocessing Test Passed")


# TEST 2: MODEL TRAINING
def test_model_training():

    data = pd.DataFrame({
        "solar_irradiance_wm2": [
            100, 150, 200, 250, 300, 350,
            500, 550, 600, 650, 700, 750,
            800, 850, 900, 950, 1000, 1050
        ],
        "temperature_c": [
            20, 21, 22, 23, 24, 25,
            26, 27, 28, 29, 30, 31,
            32, 33, 34, 35, 36, 37
        ],
        "cloud_cover_pct": [
            90, 85, 80, 75, 70, 65,
            50, 45, 40, 35, 30, 25,
            20, 15, 10, 8, 5, 2
        ],
        "humidity_pct": [
            90, 85, 80, 75, 70, 65,
            60, 55, 50, 45, 40, 35,
            30, 25, 20, 15, 10, 5
        ],
        "wind_speed_kmh": [
            3, 4, 5, 6, 7, 8,
            4, 5, 6, 7, 8, 9,
            3, 4, 5, 6, 7, 8
        ],
        "panel_tilt_degrees": [
            15, 20, 25, 30, 35, 40,
            15, 20, 25, 30, 35, 40,
            15, 20, 25, 30, 35, 40
        ],
        "power_output_category": [
            "low", "low", "low", "low", "low", "low",
            "medium", "medium", "medium", "medium",
            "medium", "medium",
            "high", "high", "high", "high", "high", "high"
        ]
    })

    X, y, preprocessor, encoder = prepare_data(data)

    X_train, X_test, y_train, y_test = split_data(X, y)

    model = get_models()["Random Forest"]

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

    assert len(predictions) == len(y_test)

    assert 0 <= metrics["accuracy"] <= 1

    assert 0 <= metrics["macro_f1"] <= 1

    print("Model Training Test Passed")


# TEST 3: MODEL PREDICTION
def test_prediction():

    data = pd.DataFrame({
        "solar_irradiance_wm2": [
            100, 200, 300, 400, 500, 600,
            700, 800, 900
        ],
        "temperature_c": [
            20, 21, 22, 23, 25, 28, 30, 32, 35
        ],
        "cloud_cover_pct": [
            90, 80, 70, 60, 50, 40, 30, 20, 10
        ],
        "humidity_pct": [
            90, 80, 70, 60, 50, 40, 30, 20, 10
        ],
        "wind_speed_kmh": [3, 4, 5, 6, 7, 8, 9, 5, 4],
        "panel_tilt_degrees": [
            15, 20, 25, 30, 35, 40, 30, 25, 20
        ],
        "power_output_category": [
            "low", "low", "low",
            "medium", "medium", "medium",
            "high", "high", "high"
        ]
    })

    X, y, preprocessor, encoder = prepare_data(data)

    model = get_models()["Random Forest"]

    trained = train_model(X, y, preprocessor, model)

    predictions = trained.predict(X)

    assert set(predictions).issubset(set(y))

    print("Prediction Test Passed")
