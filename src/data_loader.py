"""Data loading and preparation module."""

import pandas as pd
import numpy as np


def load_raw_data() -> pd.DataFrame:
    """Load raw sample data for the food recommendation system."""
    data = {
        "user_id": [103, 122, 152, 21, 49, 175, 51, 60, 84, 81],
        "timestamp": [
            "2026-02-26 02:34:44.524634",
            "2026-02-26 18:34:44.527339",
            "2026-03-14 19:34:44.527616",
            "2026-03-17 05:34:44.527864",
            "2026-02-19 07:34:44.528104",
            "2026-02-15 22:34:44.528289",
            "2026-03-10 20:34:44.528449",
            "2026-03-03 23:34:44.528589",
            "2026-02-18 02:34:44.528712",
            "2026-03-13 23:34:44.528846",
        ],
        "day": [
            "Thursday",
            "Thursday",
            "Saturday",
            "Tuesday",
            "Thursday",
            "Sunday",
            "Tuesday",
            "Tuesday",
            "Wednesday",
            "Friday",
        ],
        "time": [
            "breakfast",
            "dinner",
            "dinner",
            "breakfast",
            "breakfast",
            "dinner",
            "dinner",
            "dinner",
            "breakfast",
            "dinner",
        ],
        "dish": [
            "Pongal",
            "Noodles",
            "Shawarma",
            "Idli",
            "Uttapam",
            "Pizza",
            "Biryani",
            "Butter Chicken",
            "Uttapam",
            "Pizza",
        ],
        "cuisine": [
            "South Indian",
            "Chinese",
            "Arabic",
            "South Indian",
            "South Indian",
            "Italian",
            "North Indian",
            "North Indian",
            "South Indian",
            "Italian",
        ],
        "veg_nonveg": [
            "veg",
            "veg",
            "nonveg",
            "veg",
            "veg",
            "nonveg",
            "nonveg",
            "nonveg",
            "veg",
            "veg",
        ],
        "price": [151, 167, 373, 101, 267, 399, 246, 344, 343, 81],
        "rating": [4.2, 4.2, 3.4, 3.9, 3.9, 3.1, 4.9, 3.2, 3.3, 4.0],
        "days_since_last_order": [12, 4, 1, 12, 14, 8, 1, 9, 14, 13],
        "low_engagement": [1, 0, 0, 1, 1, 1, 0, 1, 1, 1],
    }
    return pd.DataFrame(data)


def load_data_from_csv(filepath: str) -> pd.DataFrame:
    """Load data from a CSV file."""
    return pd.read_csv(filepath)


def augment_dataset(
    df: pd.DataFrame, multiplier: int = 50, random_seed: int = 42
) -> pd.DataFrame:
    """
    Augment the dataset by replicating and adding noise.

    Args:
        df: Original DataFrame
        multiplier: Number of times to replicate
        random_seed: Random seed for reproducibility

    Returns:
        Augmented DataFrame
    """
    np.random.seed(random_seed)
    augmented_df = pd.concat([df] * multiplier, ignore_index=True)

    augmented_df["price"] += np.random.randint(-20, 20, size=len(augmented_df))
    augmented_df["rating"] += np.random.uniform(-0.5, 0.5, size=len(augmented_df))
    augmented_df["rating"] = augmented_df["rating"].clip(1, 5)
    augmented_df["days_since_last_order"] += np.random.randint(
        -1, 2, size=len(augmented_df)
    )
    augmented_df["days_since_last_order"] = augmented_df["days_since_last_order"].clip(
        0, None
    )

    return augmented_df
