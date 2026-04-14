"""Feature engineering and preprocessing module."""

import pandas as pd


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert timestamp to datetime components and engineer features.

    Args:
        df: Input DataFrame with 'timestamp' column

    Returns:
        DataFrame with engineered features
    """
    df_processed = df.copy()

    df_processed["timestamp"] = pd.to_datetime(df_processed["timestamp"])
    df_processed["hour"] = df_processed["timestamp"].dt.hour
    df_processed["is_weekend"] = (
        df_processed["timestamp"].dt.dayofweek.isin([5, 6]).astype(int)
    )

    df_processed["price_category"] = pd.qcut(
        df_processed["price"], q=3, labels=["low", "medium", "high"]
    )

    return df_processed


def get_feature_columns() -> dict:
    """
    Get the feature column definitions.

    Returns:
        Dictionary with categorical and numerical feature lists
    """
    return {
        "categorical": ["day", "time", "cuisine", "veg_nonveg", "price_category"],
        "numerical": ["price", "rating", "days_since_last_order", "hour", "is_weekend"],
        "engagement_target": "low_engagement",
        "time_target": "time",
    }


def get_time_prediction_features() -> dict:
    """Get feature columns for time prediction model."""
    return {
        "categorical": ["day", "cuisine", "veg_nonveg"],
        "numerical": ["price", "rating", "days_since_last_order", "hour", "is_weekend"],
    }
