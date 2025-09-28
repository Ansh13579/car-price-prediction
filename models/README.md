# Models Directory

This directory will contain trained machine learning models saved as pickle files.

## Expected Files:
- `linear_regression.pkl` - Linear Regression model
- `random_forest.pkl` - Random Forest model  
- `xgboost.pkl` - XGBoost model

## Usage:
Models are automatically saved here when running:
```bash
python src/train_model.py --save-models
```

## Loading Models:
Use the predictor module to load and use saved models:
```python
from src.predictor import CarPricePredictor

predictor = CarPricePredictor('models/random_forest.pkl')
```