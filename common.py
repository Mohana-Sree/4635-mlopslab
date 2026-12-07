
# ============================================================
# COMMON FUNCTIONS - SOLAR POWER CLASSIFICATION
# ============================================================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    StandardScaler,
    LabelEncoder,
    OneHotEncoder
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# Dataset configuration
DATASET = "set5_solar_power.csv"
TARGET = "power_output_category"

FEATURES = [
    "solar_irradiance_wm2",
    "temperature_c",
    "cloud_cover_pct",
    "humidity_pct",
    "wind_speed_kmh",
    "panel_tilt_degrees"
]


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_data(path=DATASET):

    df = pd.read_csv(path)

    required = FEATURES + [TARGET]

    missing_columns = [
        col for col in required if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df[required].copy()

    df = df.drop_duplicates()

    df[TARGET] = (
        df[TARGET].astype(str).str.strip().str.lower()
    )

    df = df[df[TARGET].isin(["low", "medium", "high"])]

    df = df.dropna(subset=[TARGET])

    return df


# ============================================================
# 2. PREPROCESSING
# ============================================================

def prepare_data(df):

    X = df[FEATURES].copy()

    y = df[TARGET].copy()

    label_encoder = LabelEncoder()

    y_encoded = label_encoder.fit_transform(y)

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, FEATURES)
    ])

    return X, y_encoded, preprocessor, label_encoder


# ============================================================
# 3. TRAIN TEST SPLIT
# ============================================================

def split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


# ============================================================
# 4. DEFINE MODELS
# ============================================================

def get_models():

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    }


# ============================================================
# 5. TRAIN MODEL
# ============================================================

def train_model(X_train, y_train, preprocessor, model):

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    return pipeline


# ============================================================
# 6. EVALUATE MODEL
# ============================================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),

        "macro_precision": precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        )
    }

    return predictions, metrics
