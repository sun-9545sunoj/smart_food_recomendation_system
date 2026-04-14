"""Main entry point for the Food Recommendation System."""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_generator import generate_enhanced_dataset, get_data_summary
from src.preprocessing import preprocess_data
from src.models import train_engagement_model, train_time_model
from src.recommendation import RecommendationEngine, create_sample_context


def main():
    """Main execution function."""
    print("=" * 60)
    print("Food Recommendation System - Churn Prediction")
    print("=" * 60)

    print("\n[1/6] Generating synthetic data...")
    df = generate_enhanced_dataset(
        n_users=200, orders_per_user=15, save_path="data/train_data.csv"
    )
    summary = get_data_summary(df)
    print(
        f"      Generated {summary['total_records']} records for {summary['unique_users']} users"
    )
    print(
        f"      Engagement: Low={summary['engagement_distribution'].get(1, 0)}, Normal={summary['engagement_distribution'].get(0, 0)}"
    )

    print("\n[2/6] Preprocessing data...")
    df_features = preprocess_data(df)
    print(f"      Features engineered: hour, is_weekend, price_category")

    print("\n[3/6] Training Engagement Prediction Model (Logistic Regression)...")
    engagement_model, engagement_metrics, _ = train_engagement_model(df_features)
    print(f"      ROC-AUC Score: {engagement_metrics['roc_auc_score']:.4f}")

    print("\n[4/6] Training Time Context Model (Random Forest)...")
    time_model, time_metrics, _ = train_time_model(df_features)
    print(f"      Accuracy: {time_metrics['accuracy']:.4f}")

    print("\n[5/6] Generating recommendations...")
    engine = RecommendationEngine(
        engagement_model=engagement_model,
        time_model=time_model,
        user_history_df=df_features,
        k=3,
    )

    sample_context = create_sample_context(
        day="Friday",
        time="dinner",
        cuisine="South Indian",
        veg_nonveg="veg",
        price_category="medium",
        price=150,
        rating=4.0,
        days_since_last_order=15,
        hour=19,
        is_weekend=0,
    )

    result = engine.generate(user_id=101, current_context_features=sample_context)

    print("\n" + "=" * 60)
    print("RECOMMENDATION OUTPUT")
    print("=" * 60)
    print(json.dumps(result, indent=2))

    return result


if __name__ == "__main__":
    main()
