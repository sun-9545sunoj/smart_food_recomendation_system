"""Recommendation engine module."""

import pandas as pd
import json
from typing import Optional


class RecommendationEngine:
    """Generates personalized food recommendations for users."""

    def __init__(
        self, engagement_model, time_model, user_history_df: pd.DataFrame, k: int = 3
    ):
        """
        Initialize the recommendation engine.

        Args:
            engagement_model: Trained EngagementModel
            time_model: Trained TimeContextModel
            user_history_df: Historical order data
            k: Number of recommendations to return
        """
        self.engagement_model = engagement_model
        self.time_model = time_model
        self.user_history_df = user_history_df
        self.k = k
        self.catalog = self._build_catalog()

    def _build_catalog(self) -> pd.DataFrame:
        """Build the dish catalog from historical data."""
        return self.user_history_df[
            ["dish", "cuisine", "veg_nonveg", "time", "price", "rating"]
        ].drop_duplicates()

    def _get_user_preferences(self, user_id: int) -> dict:
        """Extract user preferences from history."""
        user_past = self.user_history_df[self.user_history_df["user_id"] == user_id]

        if len(user_past) == 0:
            return None

        return {
            "preferred_cuisine": user_past["cuisine"].mode()[0],
            "dietary_pref": user_past["veg_nonveg"].mode()[0],
            "avg_price": user_past["price"].mean(),
            "avg_rating": user_past["rating"].mean(),
        }

    def _predict_context(self, context_df: pd.DataFrame) -> str:
        """Predict the optimal time for recommendation."""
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

        context_features = context_df[feature_cols]
        predicted_time = self.time_model.predict(context_features)[0]

        return predicted_time

    def generate(
        self, user_id: int, current_context_features: dict, threshold: float = 0.5
    ) -> dict:
        """
        Generate personalized recommendations for a user.

        Args:
            user_id: User identifier
            current_context_features: Current context (day, time, cuisine, etc.)
            threshold: Threshold for triggering re-engagement

        Returns:
            Recommendation result dictionary
        """
        context_df = pd.DataFrame([current_context_features])

        churn_prob = self.engagement_model.predict_proba(context_df)[0]

        user_prefs = self._get_user_preferences(user_id)
        if user_prefs is None:
            return {"error": f"User {user_id} not found in history"}

        predicted_time = self._predict_context(context_df)

        candidates = self.catalog[
            (self.catalog["veg_nonveg"] == user_prefs["dietary_pref"])
            & (self.catalog["time"] == predicted_time)
        ]

        if len(candidates) == 0:
            return {
                "user_id": user_id,
                "low_engagement_probability": round(churn_prob, 3),
                "predicted_optimal_time": predicted_time,
                "preferred_cuisine": user_prefs["preferred_cuisine"],
                "recommendations": [],
            }

        candidates = candidates.copy()
        candidates["score"] = (
            candidates["rating"]
            + (candidates["cuisine"] == user_prefs["preferred_cuisine"]).astype(float)
            * 0.5
        )

        top_recs = candidates.sort_values(by="score", ascending=False).head(self.k)

        return {
            "user_id": user_id,
            "low_engagement_probability": round(churn_prob, 3),
            "predicted_optimal_time": predicted_time,
            "preferred_cuisine": user_prefs["preferred_cuisine"],
            "recommendations": top_recs[["dish", "cuisine", "rating", "score"]].to_dict(
                "records"
            ),
        }


def create_sample_context(
    day: str = "Friday",
    time: str = "dinner",
    cuisine: str = "South Indian",
    veg_nonveg: str = "veg",
    price_category: str = "medium",
    price: int = 150,
    rating: float = 4.0,
    days_since_last_order: int = 15,
    hour: int = 19,
    is_weekend: int = 0,
) -> dict:
    """Create a sample context for testing recommendations."""
    return {
        "day": day,
        "time": time,
        "cuisine": cuisine,
        "veg_nonveg": veg_nonveg,
        "price_category": price_category,
        "price": price,
        "rating": rating,
        "days_since_last_order": days_since_last_order,
        "hour": hour,
        "is_weekend": is_weekend,
    }
