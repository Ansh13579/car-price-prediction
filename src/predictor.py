"""
Prediction utilities for car price prediction.
"""

import pandas as pd
import numpy as np
import joblib
import logging
from .data_preprocessor import DataPreprocessor

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CarPricePredictor:
    """
    A class to make predictions using trained models.
    """
    
    def __init__(self, model_path=None, preprocessor=None):
        """
        Initialize the predictor.
        
        Args:
            model_path (str, optional): Path to the saved model
            preprocessor (DataPreprocessor, optional): Fitted preprocessor
        """
        self.model = None
        self.preprocessor = preprocessor or DataPreprocessor()
        
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path):
        """
        Load a trained model.
        
        Args:
            model_path (str): Path to the saved model
        """
        try:
            self.model = joblib.load(model_path)
            logger.info(f"Model loaded successfully from {model_path}")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def preprocess_input(self, data):
        """
        Preprocess input data for prediction.
        
        Args:
            data (pd.DataFrame): Raw input data
            
        Returns:
            pd.DataFrame: Preprocessed data
        """
        # Clean data
        data_clean = self.preprocessor.clean_data(data)
        
        # Encode categorical features (without fitting)
        data_encoded = self.preprocessor.encode_categorical_features(data_clean, fit=False)
        
        # Scale features (without fitting)
        data_scaled = self.preprocessor.scale_features(data_encoded, fit=False)
        
        return data_scaled
    
    def predict_single(self, car_data):
        """
        Predict price for a single car.
        
        Args:
            car_data (dict): Dictionary containing car features
            
        Returns:
            float: Predicted price
        """
        if self.model is None:
            raise ValueError("No model loaded. Please load a model first.")
        
        # Convert to DataFrame
        df = pd.DataFrame([car_data])
        
        # Preprocess
        df_processed = self.preprocess_input(df)
        
        # Make prediction
        prediction = self.model.predict(df_processed)[0]
        
        return prediction
    
    def predict_batch(self, data_path=None, data=None):
        """
        Predict prices for multiple cars.
        
        Args:
            data_path (str, optional): Path to CSV file with car data
            data (pd.DataFrame, optional): DataFrame with car data
            
        Returns:
            np.array: Predicted prices
        """
        if self.model is None:
            raise ValueError("No model loaded. Please load a model first.")
        
        if data_path:
            data = pd.read_csv(data_path)
        elif data is None:
            raise ValueError("Either data_path or data must be provided.")
        
        # Preprocess
        data_processed = self.preprocess_input(data)
        
        # Make predictions
        predictions = self.model.predict(data_processed)
        
        return predictions
    
    def predict_with_confidence(self, car_data, n_estimations=100):
        """
        Predict price with confidence interval (for ensemble models).
        
        Args:
            car_data (dict): Dictionary containing car features
            n_estimations (int): Number of estimations for confidence interval
            
        Returns:
            dict: Prediction with confidence interval
        """
        if self.model is None:
            raise ValueError("No model loaded. Please load a model first.")
        
        # Convert to DataFrame
        df = pd.DataFrame([car_data])
        
        # Preprocess
        df_processed = self.preprocess_input(df)
        
        # Make prediction
        prediction = self.model.predict(df_processed)[0]
        
        # For ensemble models, try to get prediction intervals
        if hasattr(self.model, 'estimators_'):
            # For Random Forest, get predictions from individual trees
            tree_predictions = []
            for estimator in self.model.estimators_[:n_estimations]:
                tree_pred = estimator.predict(df_processed)[0]
                tree_predictions.append(tree_pred)
            
            tree_predictions = np.array(tree_predictions)
            lower_bound = np.percentile(tree_predictions, 2.5)
            upper_bound = np.percentile(tree_predictions, 97.5)
            
            return {
                'predicted_price': prediction,
                'confidence_interval_lower': lower_bound,
                'confidence_interval_upper': upper_bound,
                'confidence_level': 0.95
            }
        else:
            # For non-ensemble models, return prediction only
            return {
                'predicted_price': prediction,
                'confidence_interval_lower': None,
                'confidence_interval_upper': None,
                'confidence_level': None
            }


def create_sample_prediction():
    """
    Create a sample prediction to demonstrate usage.
    """
    # Sample car data
    sample_car = {
        'brand': 'Toyota',
        'model': 'Camry',
        'year': 2020,
        'engine_size': 2.5,
        'horsepower': 203,
        'fuel_type': 'Gasoline',
        'transmission': 'Automatic',
        'mileage': 15000
    }
    
    return sample_car


def main():
    """
    Main function to demonstrate prediction usage.
    """
    # Note: This assumes you have a trained model saved
    model_path = '../models/random_forest.pkl'
    
    try:
        # Initialize predictor
        predictor = CarPricePredictor(model_path)
        
        # Create sample data
        sample_car = create_sample_prediction()
        
        # Make prediction
        predicted_price = predictor.predict_single(sample_car)
        
        print("Sample Car Data:")
        for key, value in sample_car.items():
            print(f"  {key}: {value}")
        
        print(f"\nPredicted Price: ${predicted_price:,.2f}")
        
        # Try prediction with confidence interval
        result_with_confidence = predictor.predict_with_confidence(sample_car)
        
        print(f"\nPrediction with Confidence:")
        print(f"  Predicted Price: ${result_with_confidence['predicted_price']:,.2f}")
        if result_with_confidence['confidence_interval_lower'] is not None:
            print(f"  95% Confidence Interval: ${result_with_confidence['confidence_interval_lower']:,.2f} - ${result_with_confidence['confidence_interval_upper']:,.2f}")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        print("Make sure you have trained and saved a model first.")


if __name__ == "__main__":
    main()