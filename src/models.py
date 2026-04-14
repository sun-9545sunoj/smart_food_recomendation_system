"""Machine learning models module."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
import pickle
import os


class EngagementModel:
    """Logistic Regression model for predicting user engagement/churn."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model = None
        self.preprocessor = None
        self.categorical_features = [
            "day",
            "time",
            "cuisine",
            "veg_nonveg",
            "price_category",
        ]
        self.numerical_features = [
            "price",
            "rating",
            "days_since_last_order",
            "hour",
            "is_weekend",
        ]

    def _build_preprocessor(self) -> ColumnTransformer:
        """Build the preprocessing pipeline."""
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), self.numerical_features),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore"),
                    self.categorical_features,
                ),
            ]
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Train the engagement prediction model."""
        self.preprocessor = self._build_preprocessor()
        X_processed = self.preprocessor.fit_transform(X)

        self.model = LogisticRegression(
            random_state=self.random_state, class_weight="balanced"
        )
        self.model.fit(X_processed, y)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get probability of low engagement."""
        X_processed = self.preprocessor.transform(X)
        return self.model.predict_proba(X_processed)[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict engagement status."""
        X_processed = self.preprocessor.transform(X)
        return self.model.predict(X_processed)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """Evaluate model performance."""
        y_pred = self.predict(X_test)
        y_prob = self.predict_proba(X_test)

        return {
            "classification_report": classification_report(y_test, y_pred),
            "roc_auc_score": roc_auc_score(y_test, y_prob),
        }

    def save(self, filepath: str) -> None:
        """Save model to disk."""
        with open(filepath, "wb") as f:
            pickle.dump({"model": self.model, "preprocessor": self.preprocessor}, f)

    def load(self, filepath: str) -> None:
        """Load model from disk."""
        with open(filepath, "rb") as f:
            data = pickle.load(f)
            self.model = data["model"]
            self.preprocessor = data["preprocessor"]


class TimeContextModel:
    """Random Forest model for predicting next order time (breakfast/dinner)."""

    def __init__(self, random_state: int = 42, n_estimators: int = 100):
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.model = None
        self.preprocessor = None
        self.label_encoder = None
        self.categorical_features = ["day", "cuisine", "veg_nonveg"]
        self.numerical_features = [
            "price",
            "rating",
            "days_since_last_order",
            "hour",
            "is_weekend",
        ]

    def _build_preprocessor(self) -> ColumnTransformer:
        """Build the preprocessing pipeline."""
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), self.numerical_features),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore"),
                    self.categorical_features,
                ),
            ]
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Train the time context prediction model."""
        self.preprocessor = self._build_preprocessor()
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)

        X_processed = self.preprocessor.fit_transform(X)

        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators, random_state=self.random_state
        )
        self.model.fit(X_processed, y_encoded)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict the time of next order."""
        X_processed = self.preprocessor.transform(X)
        y_pred_encoded = self.model.predict(X_processed)
        return self.label_encoder.inverse_transform(y_pred_encoded)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities for each class."""
        X_processed = self.preprocessor.transform(X)
        return self.model.predict_proba(X_processed)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """Evaluate model performance."""
        y_pred = self.predict(X_test)

        return {
            "accuracy": accuracy_score(y_test, y_pred),
            "class_mapping": dict(
                zip(
                    self.label_encoder.classes_,
                    self.label_encoder.transform(self.label_encoder.classes_),
                )
            ),
        }

    def save(self, filepath: str) -> None:
        """Save model to disk."""
        with open(filepath, "wb") as f:
            pickle.dump(
                {
                    "model": self.model,
                    "preprocessor": self.preprocessor,
                    "label_encoder": self.label_encoder,
                },
                f,
            )

    def load(self, filepath: str) -> None:
        """Load model from disk."""
        with open(filepath, "rb") as f:
            data = pickle.load(f)
            self.model = data["model"]
            self.preprocessor = data["preprocessor"]
            self.label_encoder = data["label_encoder"]


def train_engagement_model(
    df_features: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple:
    """Train and evaluate the engagement model."""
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

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = EngagementModel(random_state=random_state)
    model.fit(X_train, y_train)
    metrics = model.evaluate(X_test, y_test)

    return model, metrics, (X_test, y_test)


def train_time_model(
    df_features: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> tuple:
    """Train and evaluate the time context model."""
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

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = TimeContextModel(random_state=random_state)
    model.fit(X_train, y_train)
    metrics = model.evaluate(X_test, y_test)

    return model, metrics, (X_test, y_test)
