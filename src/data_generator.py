"""Enhanced data generation module for training robust models."""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random


CUISINES = [
    "South Indian",
    "Chinese",
    "Italian",
    "North Indian",
    "Arabic",
    "Mexican",
    "Thai",
    "Japanese",
    "Korean",
    "Mediterranean",
]
DISHES_BY_CUISINE = {
    "South Indian": [
        "Pongal",
        "Idli",
        "Dosa",
        "Uttapam",
        "Vada",
        "Sambar Rice",
        "Rasam",
        "Podi Dosa",
        "Masala Dosa",
        "Rava Idli",
    ],
    "Chinese": [
        "Noodles",
        "Fried Rice",
        "Manchurian",
        "Spring Roll",
        "Dim Sum",
        "Hot and Sour Soup",
        "Fried Wonton",
        "Kung Pao Chicken",
        "Mango Chicken",
        "Schezwan Fried Rice",
    ],
    "Italian": [
        "Pizza",
        "Pasta",
        "Lasagna",
        "Risotto",
        "Bruschetta",
        "Tiramisu",
        "Garlic Bread",
        "Carbonara",
        "Margherita Pizza",
        "Alfredo Pasta",
    ],
    "North Indian": [
        "Biryani",
        "Butter Chicken",
        "Dal Makhani",
        "Palak Paneer",
        "Naan",
        "Kebab",
        "Korma",
        "Rogan Josh",
        "Pav Bhaji",
        "Chole Bhature",
    ],
    "Arabic": [
        "Shawarma",
        "Falafel",
        "Hummus",
        "Kebab",
        "Tabbouleh",
        "Fattoush",
        "Baklava",
        "Kunafa",
        "Falafel Wrap",
        "Mandazi",
    ],
    "Mexican": [
        "Tacos",
        "Burrito",
        "Quesadilla",
        "Enchiladas",
        "Guacamole",
        "Nachos",
        "Tortilla Chips",
        "Churros",
        "Tamales",
        "Salsa",
    ],
    "Thai": [
        "Pad Thai",
        "Green Curry",
        "Tom Yum Soup",
        "Spring Roll",
        "Massaman Curry",
        "Basil Chicken",
        "Drunken Noodles",
        "Tom Kha Gai",
        "Mango Sticky Rice",
        "Papaya Salad",
    ],
    "Japanese": [
        "Sushi",
        "Ramen",
        "Tempura",
        "Teriyaki",
        "Udon",
        "Miso Soup",
        "Gyoza",
        "Curry Rice",
        "Yakitori",
        "Matcha Dessert",
    ],
    "Korean": [
        "Bibimbap",
        "Kimchi",
        "Tteokbokki",
        "Korean BBQ",
        "Fried Rice",
        "Japchae",
        "Samgyeopsal",
        "Kimbap",
        "Mandu",
        "Budae Jjigae",
    ],
    "Mediterranean": [
        "Falafel",
        "Hummus",
        "Tabbouleh",
        "Greek Salad",
        "Pita Bread",
        "Dolma",
        "Lamb Kebab",
        "Shawarma",
        "Fattoush",
        "Baklava",
    ],
}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MEAL_TIMES = ["breakfast", "lunch", "dinner"]
DIETARY = ["veg", "nonveg"]

USER_PROFILES = {
    "regular_healthy": {
        "cuisine_weights": {
            "South Indian": 0.4,
            "Chinese": 0.2,
            "Japanese": 0.2,
            "Thai": 0.2,
        },
        "price_range": (100, 250),
        "rating_preference": (3.5, 5.0),
        "order_frequency": 3,
    },
    "budget_saver": {
        "cuisine_weights": {"South Indian": 0.5, "Chinese": 0.3, "North Indian": 0.2},
        "price_range": (50, 150),
        "rating_preference": (3.0, 4.5),
        "order_frequency": 5,
    },
    "foodie_explorer": {
        "cuisine_weights": {
            "Italian": 0.2,
            "Thai": 0.2,
            "Japanese": 0.2,
            "Mexican": 0.2,
            "Korean": 0.2,
        },
        "price_range": (200, 500),
        "rating_preference": (4.0, 5.0),
        "order_frequency": 2,
    },
    "weekend_warrior": {
        "cuisine_weights": {
            "North Indian": 0.3,
            "Italian": 0.3,
            "Arabic": 0.2,
            "Mexican": 0.2,
        },
        "price_range": (150, 400),
        "rating_preference": (3.5, 5.0),
        "order_frequency": 2,
    },
    "late_night_shopper": {
        "cuisine_weights": {"Chinese": 0.4, "North Indian": 0.3, "Italian": 0.3},
        "price_range": (100, 300),
        "rating_preference": (3.0, 4.5),
        "order_frequency": 4,
    },
    "health_conscious": {
        "cuisine_weights": {
            "South Indian": 0.3,
            "Japanese": 0.3,
            "Thai": 0.2,
            "Mediterranean": 0.2,
        },
        "price_range": (150, 350),
        "rating_preference": (4.0, 5.0),
        "order_frequency": 3,
    },
    "family_person": {
        "cuisine_weights": {
            "North Indian": 0.3,
            "South Indian": 0.3,
            "Chinese": 0.2,
            "Italian": 0.2,
        },
        "price_range": (150, 400),
        "rating_preference": (3.5, 4.8),
        "order_frequency": 2,
    },
    "quick_bite": {
        "cuisine_weights": {"South Indian": 0.4, "Chinese": 0.4, "North Indian": 0.2},
        "price_range": (50, 150),
        "rating_preference": (3.0, 4.0),
        "order_frequency": 6,
    },
    "occasion_celebrator": {
        "cuisine_weights": {
            "Italian": 0.3,
            "Japanese": 0.3,
            "Thai": 0.2,
            "Mexican": 0.2,
        },
        "price_range": (300, 600),
        "rating_preference": (4.5, 5.0),
        "order_frequency": 1,
    },
    "inconsistent": {
        "cuisine_weights": {c: 1.0 / len(CUISINES) for c in CUISINES},
        "price_range": (80, 400),
        "rating_preference": (2.5, 5.0),
        "order_frequency": 4,
    },
}


def generate_user_data(
    n_users: int = 200, orders_per_user: int = 15, random_seed: int = 42
) -> pd.DataFrame:
    """
    Generate synthetic data for multiple users with diverse ordering behaviors.

    Args:
        n_users: Number of unique users to generate
        orders_per_user: Number of orders per user
        random_seed: Random seed for reproducibility

    Returns:
        DataFrame with synthetic order data
    """
    np.random.seed(random_seed)
    random.seed(random_seed)

    all_orders = []
    user_ids = list(range(100, 100 + n_users))

    for user_id in user_ids:
        profile_name = random.choice(list(USER_PROFILES.keys()))
        profile = USER_PROFILES[profile_name]

        cuisine_weights = list(profile["cuisine_weights"].keys())
        cuisine_probs = list(profile["cuisine_weights"].values())

        start_date = datetime(2025, 1, 1)

        for order_idx in range(orders_per_user):
            day_offset = np.random.exponential(scale=3)
            if random.random() < 0.3:
                day_offset += np.random.uniform(7, 21)

            order_date = start_date + timedelta(days=day_offset)

            day = order_date.strftime("%A")
            hour = np.random.choice(
                [7, 8, 9, 12, 13, 14, 18, 19, 20, 21, 22, 23],
                p=[0.1, 0.1, 0.05, 0.1, 0.1, 0.05, 0.15, 0.15, 0.1, 0.05, 0.03, 0.02],
            )

            if hour < 11:
                meal_time = "breakfast"
            elif hour < 15:
                meal_time = "lunch"
            else:
                meal_time = "dinner"

            cuisine = random.choices(cuisine_weights, weights=cuisine_probs, k=1)[0]
            dish = random.choice(DISHES_BY_CUISINE[cuisine])

            if "healthy" in profile_name or "conscious" in profile_name:
                veg_nonveg = random.choices(["veg", "nonveg"], weights=[0.7, 0.3])[0]
            else:
                veg_nonveg = random.choices(["veg", "nonveg"], weights=[0.4, 0.6])[0]

            price_base = np.random.uniform(*profile["price_range"])
            price = int(price_base * np.random.uniform(0.8, 1.2))
            price = max(50, min(600, price))

            rating = np.random.uniform(*profile["rating_preference"])
            rating = round(rating + np.random.uniform(-0.5, 0.5), 1)
            rating = max(1.0, min(5.0, rating))

            if order_idx == 0:
                days_since_last = np.random.randint(5, 21)
            else:
                days_since_last = int(day_offset)
                days_since_last = max(1, min(30, days_since_last))

            engagement_score = calculate_engagement(
                rating, days_since_last, profile, order_idx, orders_per_user
            )
            low_engagement = 1 if engagement_score < 0.5 else 0

            order_record = {
                "user_id": user_id,
                "timestamp": order_date.strftime("%Y-%m-%d %H:%M:%S"),
                "day": day,
                "time": meal_time,
                "dish": dish,
                "cuisine": cuisine,
                "veg_nonveg": veg_nonveg,
                "price": price,
                "rating": round(rating, 1),
                "days_since_last_order": days_since_last,
                "low_engagement": low_engagement,
            }
            all_orders.append(order_record)

    df = pd.DataFrame(all_orders)
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    return df


def calculate_engagement(
    rating: float,
    days_since_last: int,
    profile: dict,
    order_idx: int,
    total_orders: int,
) -> float:
    """Calculate engagement score based on various factors."""
    rating_score = (rating - 1) / 4

    if days_since_last <= 3:
        recency_score = 1.0
    elif days_since_last <= 7:
        recency_score = 0.7
    elif days_since_last <= 14:
        recency_score = 0.4
    else:
        recency_score = 0.1

    consistency_score = min(order_idx / max(1, total_orders // 2), 1.0)

    engagement = (
        (rating_score * 0.3) + (recency_score * 0.5) + (consistency_score * 0.2)
    )
    return engagement


def augment_with_noise(
    df: pd.DataFrame, noise_level: float = 0.1, random_seed: int = 42
) -> pd.DataFrame:
    """
    Augment data by adding realistic noise.

    Args:
        df: Original DataFrame
        noise_level: Level of noise to add
        random_seed: Random seed

    Returns:
        Augmented DataFrame
    """
    np.random.seed(random_seed)

    df_aug = df.copy()

    price_noise = np.random.normal(0, df_aug["price"].std() * noise_level, len(df_aug))
    df_aug["price"] = (df_aug["price"] + price_noise).astype(int).clip(50, 800)

    rating_noise = np.random.normal(0, 0.3 * noise_level, len(df_aug))
    df_aug["rating"] = (df_aug["rating"] + rating_noise).clip(1.0, 5.0).round(1)

    days_noise = np.random.normal(0, 2 * noise_level, len(df_aug))
    df_aug["days_since_last_order"] = (
        (df_aug["days_since_last_order"] + days_noise).clip(1, 45).astype(int)
    )

    return df_aug


def generate_enhanced_dataset(
    n_users: int = 200, orders_per_user: int = 15, save_path: str = None
) -> pd.DataFrame:
    """
    Generate comprehensive dataset with optional augmentation.

    Args:
        n_users: Number of unique users
        orders_per_user: Orders per user
        save_path: Optional path to save CSV

    Returns:
        Generated DataFrame
    """
    print(f"Generating data for {n_users} users with {orders_per_user} orders each...")
    df = generate_user_data(n_users=n_users, orders_per_user=orders_per_user)

    print("Augmenting with noise...")
    df_augmented = augment_with_noise(df)

    if save_path:
        df_augmented.to_csv(save_path, index=False)
        print(f"Data saved to {save_path}")

    return df_augmented


def get_data_summary(df: pd.DataFrame) -> dict:
    """Get summary statistics of the generated data."""
    return {
        "total_records": len(df),
        "unique_users": df["user_id"].nunique(),
        "avg_orders_per_user": len(df) / df["user_id"].nunique(),
        "engagement_distribution": df["low_engagement"].value_counts().to_dict(),
        "cuisine_distribution": df["cuisine"].value_counts().to_dict(),
        "avg_price": round(df["price"].mean(), 2),
        "avg_rating": round(df["rating"].mean(), 2),
        "avg_days_since_order": round(df["days_since_last_order"].mean(), 2),
    }


if __name__ == "__main__":
    df = generate_enhanced_dataset(
        n_users=200, orders_per_user=15, save_path="data/train_data.csv"
    )
    summary = get_data_summary(df)
    print("\nDataset Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
