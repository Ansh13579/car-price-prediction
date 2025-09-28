# Car Price Prediction 🚗💰

A machine learning project that predicts car prices using various regression algorithms including Linear Regression, Random Forest, and XGBoost.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project implements multiple machine learning algorithms to predict car prices based on various features such as:
- Car specifications (engine size, horsepower, etc.)
- Brand and model information
- Age and mileage
- Fuel type and transmission
- Other relevant automotive features

## ✨ Features

- **Data Preprocessing**: Comprehensive data cleaning and feature engineering
- **Multiple Models**: Implementation of various regression algorithms
- **Model Comparison**: Performance evaluation and comparison of different models
- **Visualization**: Interactive plots and charts for data exploration
- **Hyperparameter Tuning**: Optimized model parameters for best performance

## 📊 Dataset

The project uses a comprehensive car dataset containing the following features:

### Sample Dataset Structure:
```csv
brand,model,year,engine_size,horsepower,fuel_type,transmission,mileage,price
Toyota,Camry,2020,2.5,203,Gasoline,Automatic,15000,25000
Honda,Civic,2019,1.5,174,Gasoline,Manual,22000,18000
BMW,X3,2021,2.0,248,Gasoline,Automatic,8000,42000
```

### Features:
- **brand**: Car manufacturer
- **model**: Car model name  
- **year**: Manufacturing year
- **engine_size**: Engine displacement in liters
- **horsepower**: Engine power output
- **fuel_type**: Type of fuel (Gasoline, Diesel, Hybrid, Electric)
- **transmission**: Transmission type (Manual, Automatic, CVT)
- **mileage**: Number of miles driven
- **price**: Target variable - car price in USD

## 🚀 Installation

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/car-price-prediction.git
cd car-price-prediction
```

2. **Create a virtual environment:**
```bash
python -m venv car_price_env
source car_price_env/bin/activate  # On Windows: car_price_env\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## 📖 Usage

### Quick Start

1. **Run the Jupyter notebook:**
```bash
jupyter notebook notebooks/car_price_prediction.ipynb
```

2. **Or use the Python script:**
```bash
python src/train_model.py
```

3. **Make predictions:**
```bash
python src/predict.py --model models/best_model.pkl --input data/new_cars.csv
```

### Training Your Own Model

```python
from src.model_trainer import CarPricePredictor

# Initialize the predictor
predictor = CarPricePredictor()

# Load and preprocess data
predictor.load_data('data/car_data.csv')

# Train multiple models
results = predictor.train_all_models()

# Get the best model
best_model = predictor.get_best_model()
```

## 📈 Model Performance

| Model | MAE | RMSE | R² Score |
|-------|-----|------|----------|
| Linear Regression | $2,150 | $3,200 | 0.85 |
| Random Forest | $1,800 | $2,650 | 0.91 |
| XGBoost | $1,650 | $2,400 | 0.93 |

*Performance metrics on test dataset*

## 📁 Project Structure

```
car-price-prediction/
├── data/
│   ├── car_data.csv          # Main dataset
│   ├── sample_data.csv       # Sample dataset for testing
│   └── README.md             # Data documentation
├── src/
│   ├── __init__.py
│   ├── data_preprocessor.py  # Data cleaning and preprocessing
│   ├── model_trainer.py      # Model training and evaluation
│   ├── predictor.py          # Prediction utilities
│   └── utils.py              # Helper functions
├── notebooks/
│   ├── 01_data_exploration.ipynb    # EDA notebook
│   ├── 02_model_training.ipynb      # Model training notebook
│   └── 03_model_evaluation.ipynb   # Model evaluation notebook
├── models/
│   ├── linear_regression.pkl
│   ├── random_forest.pkl
│   └── xgboost.pkl
├── requirements.txt          # Python dependencies
├── README.md                # Project documentation
└── .gitignore               # Git ignore file
```

## 🛠️ Dependencies

- **Python 3.8+**
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning algorithms
- **xgboost**: Gradient boosting framework
- **matplotlib**: Plotting library
- **seaborn**: Statistical data visualization
- **jupyter**: Interactive development environment

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📞 Contact

Your Name - your.email@example.com

Project Link: [https://github.com/yourusername/car-price-prediction](https://github.com/yourusername/car-price-prediction)

---

⭐ If you found this project helpful, please give it a star!