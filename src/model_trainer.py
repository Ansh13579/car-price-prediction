"""
Model training module for car price prediction.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import joblib
import logging
import os
from .data_preprocessor import DataPreprocessor

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CarPricePredictor:
    """
    A class to train and evaluate car price prediction models.
    """
    
    def __init__(self):
        self.models = {
            'linear_regression': LinearRegression(),
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'xgboost': xgb.XGBRegressor(n_estimators=100, random_state=42)
        }
        self.trained_models = {}
        self.model_results = {}
        self.preprocessor = DataPreprocessor()
        
    def load_and_preprocess_data(self, file_path):
        """
        Load and preprocess data for training.
        
        Args:
            file_path (str): Path to the data file
            
        Returns:
            tuple: Preprocessed training and test data
        """
        return self.preprocessor.preprocess_data(file_path)
    
    def train_model(self, model_name, X_train, y_train):
        """
        Train a specific model.
        
        Args:
            model_name (str): Name of the model to train
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            
        Returns:
            object: Trained model
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not available. Choose from: {list(self.models.keys())}")
        
        logger.info(f"Training {model_name}...")
        model = self.models[model_name]
        model.fit(X_train, y_train)
        self.trained_models[model_name] = model
        
        return model
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """
        Evaluate a trained model.
        
        Args:
            model: Trained model
            X_test (pd.DataFrame): Test features
            y_test (pd.Series): Test target
            model_name (str): Name of the model
            
        Returns:
            dict: Evaluation metrics
        """
        y_pred = model.predict(X_test)
        
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        metrics = {
            'mae': mae,
            'rmse': rmse,
            'r2_score': r2
        }
        
        self.model_results[model_name] = metrics
        
        logger.info(f"{model_name} Results:")
        logger.info(f"  MAE: ${mae:,.2f}")
        logger.info(f"  RMSE: ${rmse:,.2f}")
        logger.info(f"  R² Score: {r2:.4f}")
        
        return metrics
    
    def train_all_models(self, file_path):
        """
        Train all available models.
        
        Args:
            file_path (str): Path to the data file
            
        Returns:
            dict: Results for all models
        """
        # Load and preprocess data
        X_train, X_test, y_train, y_test = self.load_and_preprocess_data(file_path)
        
        # Train and evaluate all models
        for model_name in self.models.keys():
            model = self.train_model(model_name, X_train, y_train)
            self.evaluate_model(model, X_test, y_test, model_name)
        
        return self.model_results
    
    def get_best_model(self):
        """
        Get the best performing model based on R² score.
        
        Returns:
            tuple: Best model name and the model object
        """
        if not self.model_results:
            raise ValueError("No models have been trained yet.")
        
        best_model_name = max(self.model_results.keys(), 
                             key=lambda x: self.model_results[x]['r2_score'])
        best_model = self.trained_models[best_model_name]
        
        logger.info(f"Best model: {best_model_name} with R² score: {self.model_results[best_model_name]['r2_score']:.4f}")
        
        return best_model_name, best_model
    
    def save_model(self, model_name, file_path):
        """
        Save a trained model to disk.
        
        Args:
            model_name (str): Name of the model to save
            file_path (str): Path to save the model
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} has not been trained yet.")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        joblib.dump(self.trained_models[model_name], file_path)
        logger.info(f"Model {model_name} saved to {file_path}")
    
    def load_model(self, file_path, model_name):
        """
        Load a trained model from disk.
        
        Args:
            file_path (str): Path to the saved model
            model_name (str): Name to assign to the loaded model
        """
        model = joblib.load(file_path)
        self.trained_models[model_name] = model
        logger.info(f"Model loaded from {file_path} as {model_name}")
        
        return model
    
    def predict(self, model_name, X):
        """
        Make predictions using a trained model.
        
        Args:
            model_name (str): Name of the model to use
            X (pd.DataFrame): Features for prediction
            
        Returns:
            np.array: Predictions
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} has not been trained yet.")
        
        model = self.trained_models[model_name]
        predictions = model.predict(X)
        
        return predictions
    
    def get_feature_importance(self, model_name):
        """
        Get feature importance for tree-based models.
        
        Args:
            model_name (str): Name of the model
            
        Returns:
            dict: Feature importance scores
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} has not been trained yet.")
        
        model = self.trained_models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            return model.feature_importances_
        else:
            logger.warning(f"Model {model_name} does not have feature_importances_ attribute")
            return None


def main():
    """
    Main function to demonstrate model training.
    """
    predictor = CarPricePredictor()
    
    # Train all models
    results = predictor.train_all_models('../data/car_data.csv')
    
    # Get best model
    best_model_name, best_model = predictor.get_best_model()
    
    # Save the best model
    predictor.save_model(best_model_name, f'../models/{best_model_name}.pkl')
    
    print("\nModel Training Completed!")
    print("\nResults Summary:")
    for model_name, metrics in results.items():
        print(f"{model_name}:")
        print(f"  MAE: ${metrics['mae']:,.2f}")
        print(f"  RMSE: ${metrics['rmse']:,.2f}")
        print(f"  R² Score: {metrics['r2_score']:.4f}")


if __name__ == "__main__":
    main()