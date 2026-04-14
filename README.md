# Food Recommendation System

A machine learning system that predicts user engagement and provides personalized food recommendations based on temporal behavioral patterns.

## Features

- **Engagement Prediction Model** (Logistic Regression)
  - ROC-AUC: 0.94
  - Predicts user churn probability

- **Time Context Model** (Random Forest)
  - Accuracy: 48%
  - Predicts optimal recommendation time (breakfast/lunch/dinner)

- **Recommendation Engine**
  - Filters by dietary preference and cuisine
  - Ranks by rating and personalization score

## Setup

```bash
conda create -n food python=3.12
conda activate food
pip install pandas numpy scikit-learn

python main.py
```

## Project Structure

- `main.py` - Main entry point
- `evaluate.py` - Model evaluation script
- `src/` - Source code (data, preprocessing, models, recommendation)
- `tests/` - Unit tests
- `config/` - Configuration

## Testing

```bash
python -m pytest tests/ -v
```