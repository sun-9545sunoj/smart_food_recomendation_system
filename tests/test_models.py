import pytest
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_raw_data, augment_dataset
from src.preprocessing import preprocess_data, get_feature_columns
from src.models import EngagementModel, TimeContextModel
from src.recommendation import RecommendationEngine


@pytest.fixture
def sample_data():
    """Load sample data for testing."""
    df = load_raw_data()
    df_aug = augment_dataset(df, multiplier=10)
    return preprocess_data(df_aug)


def test_load_raw_data():
    """Test raw data loading."""
    df = load_raw_data()
    assert len(df) == 10
    assert "user_id" in df.columns
    assert "low_engagement" in df.columns


def test_augment_dataset():
    """Test dataset augmentation."""
    df = load_raw_data()
    df_aug = augment_dataset(df, multiplier=5)
    assert len(df_aug) == 50


def test_preprocess_data():
    """Test feature engineering."""
    df = load_raw_data()
    df_processed = preprocess_data(df)
    assert "hour" in df_processed.columns
    assert "is_weekend" in df_processed.columns
    assert "price_category" in df_processed.columns


def test_feature_columns():
    """Test feature column definitions."""
    features = get_feature_columns()
    assert "categorical" in features
    assert "numerical" in features
    assert len(features["categorical"]) == 5
    assert len(features["numerical"]) == 5


def test_engagement_model_training(sample_data):
    """Test engagement model training."""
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

    X = sample_data[feature_cols]
    y = sample_data["low_engagement"]

    model = EngagementModel()
    model.fit(X, y)

    assert model.model is not None
    assert model.preprocessor is not None

    probs = model.predict_proba(X[:1])
    assert len(probs) == 1
    assert 0 <= probs[0] <= 1


def test_time_model_training(sample_data):
    """Test time context model training."""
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

    X = sample_data[feature_cols]
    y = sample_data["time"]

    model = TimeContextModel()
    model.fit(X, y)

    assert model.model is not None
    assert model.label_encoder is not None

    preds = model.predict(X[:1])
    assert len(preds) == 1
    assert preds[0] in ["breakfast", "dinner"]


def test_recommendation_engine(sample_data):
    """Test recommendation generation."""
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
    X = sample_data[feature_cols]

    eng_model = EngagementModel()
    eng_model.fit(X, sample_data["low_engagement"])

    time_cols = [
        "day",
        "cuisine",
        "veg_nonveg",
        "price",
        "rating",
        "days_since_last_order",
        "hour",
        "is_weekend",
    ]
    X_time = sample_data[time_cols]

    time_model = TimeContextModel()
    time_model.fit(X_time, sample_data["time"])

    engine = RecommendationEngine(eng_model, time_model, sample_data, k=3)

    context = {
        "day": "Friday",
        "time": "dinner",
        "cuisine": "South Indian",
        "veg_nonveg": "veg",
        "price_category": "medium",
        "price": 150,
        "rating": 4.0,
        "days_since_last_order": 15,
        "hour": 19,
        "is_weekend": 0,
    }

    result = engine.generate(user_id=103, current_context_features=context)

    assert "user_id" in result
    assert "low_engagement_probability" in result
    assert "recommendations" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
