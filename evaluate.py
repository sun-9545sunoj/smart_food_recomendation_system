"""Model Evaluation Script - Run comprehensive model evaluation."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from src.data_generator import generate_enhanced_dataset
from src.preprocessing import preprocess_data
from src.models import train_engagement_model, train_time_model


def evaluate_engagement_model(df_features):
    """Evaluate the engagement prediction model."""
    feature_cols = [
        "day",
        "time",
        "cuisine",
        "veg_nonveg",
        "price_category",
        "price",
        "rating",
        "days_since_last_order",
        "hour",
        "is_weekend",
    ]

    X = df_features[feature_cols]
    y = df_features["low_engagement"]

    model, metrics, (X_test, y_test) = train_engagement_model(df_features)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    print("\n" + "=" * 60)
    print("ENGAGEMENT MODEL (Logistic Regression) EVALUATION")
    print("=" * 60)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test, y_pred, target_names=["Engaged", "Low Engagement"]
        )
    )

    print(f"ROC-AUC Score: {metrics['roc_auc_score']:.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall: {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Score: {f1_score(y_test, y_pred):.4f}")

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"  TN={cm[0, 0]}, FP={cm[0, 1]}")
    print(f"  FN={cm[1, 0]}, TP={cm[1, 1]}")

    return model, metrics


def evaluate_time_model(df_features):
    """Evaluate the time context prediction model."""
    feature_cols = [
        "day",
        "cuisine",
        "veg_nonveg",
        "price",
        "rating",
        "days_since_last_order",
        "hour",
        "is_weekend",
    ]

    X = df_features[feature_cols]
    y = df_features["time"]

    model, metrics, (X_test, y_test) = train_time_model(df_features)

    y_pred = model.predict(X_test)

    print("\n" + "=" * 60)
    print("TIME CONTEXT MODEL (Random Forest) EVALUATION")
    print("=" * 60)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Class Distribution in Test Set: {dict(pd.Series(y_test).value_counts())}")

    return model, metrics


def cross_validate_engagement(df_features, cv_folds=5):
    """Perform cross-validation on engagement model."""
    feature_cols = [
        "day",
        "time",
        "cuisine",
        "veg_nonveg",
        "price_category",
        "price",
        "rating",
        "days_since_last_order",
        "hour",
        "is_weekend",
    ]

    X = df_features[feature_cols]
    y = df_features["low_engagement"]

    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict

    categorical_features = ["day", "time", "cuisine", "veg_nonveg", "price_category"]
    numerical_features = [
        "price",
        "rating",
        "days_since_last_order",
        "hour",
        "is_weekend",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    X_processed = preprocessor.fit_transform(X)

    model = LogisticRegression(random_state=42, class_weight="balanced")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    print("\n" + "=" * 60)
    print(f"CROSS-VALIDATION ({cv_folds}-Fold)")
    print("=" * 60)

    cv_scores = cross_val_score(model, X_processed, y, cv=cv, scoring="roc_auc")
    print(f"ROC-AUC per fold: {[round(s, 4) for s in cv_scores]}")
    print(f"Mean ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    return cv_scores


def main():
    """Run complete model evaluation."""
    print("=" * 60)
    print("FOOD RECOMMENDATION SYSTEM - MODEL EVALUATION")
    print("=" * 60)

    print("\n[1/3] Generating training data...")
    df = generate_enhanced_dataset(n_users=200, orders_per_user=15)
    print(f"      Generated {len(df)} records")

    print("\n[2/3] Preprocessing data...")
    df_features = preprocess_data(df)
    print(f"      Features engineered")

    print("\n[3/3] Evaluating models...")
    eng_model, eng_metrics = evaluate_engagement_model(df_features)
    time_model, time_metrics = evaluate_time_model(df_features)

    cv_scores = cross_validate_engagement(df_features)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Engagement Model ROC-AUC: {eng_metrics['roc_auc_score']:.4f}")
    print(f"Time Model Accuracy: {time_metrics['accuracy']:.4f}")
    print(f"Cross-Val ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
