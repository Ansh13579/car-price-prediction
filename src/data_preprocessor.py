"""
Data preprocessing module for car price prediction.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    A class to preprocess car data for machine learning models.
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.categorical_columns = ['brand', 'model', 'fuel_type', 'transmission']
        self.numerical_columns = ['year', 'engine_size', 'horsepower', 'mileage']
        
    def load_data(self, file_path):
        """
        Load data from CSV file.
        
        Args:
            file_path (str): Path to the CSV file
            
        Returns:
            pd.DataFrame: Loaded data
        """
        try:
            data = pd.read_csv(file_path)
            logger.info(f"Data loaded successfully. Shape: {data.shape}")
            return data
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def clean_data(self, data):
        """
        Clean the data by handling missing values and outliers.
        
        Args:
            data (pd.DataFrame): Raw data
            
        Returns:
            pd.DataFrame: Cleaned data
        """
        # Make a copy to avoid modifying original data
        data_clean = data.copy()
        
        # Handle missing values
        if data_clean.isnull().sum().sum() > 0:
            logger.info("Handling missing values...")
            # Fill numerical missing values with median
            for col in self.numerical_columns:
                if col in data_clean.columns and data_clean[col].isnull().sum() > 0:
                    data_clean[col].fillna(data_clean[col].median(), inplace=True)
            
            # Fill categorical missing values with mode
            for col in self.categorical_columns:
                if col in data_clean.columns and data_clean[col].isnull().sum() > 0:
                    data_clean[col].fillna(data_clean[col].mode()[0], inplace=True)
        
        # Remove outliers using IQR method for price
        if 'price' in data_clean.columns:
            Q1 = data_clean['price'].quantile(0.25)
            Q3 = data_clean['price'].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            initial_shape = data_clean.shape[0]
            data_clean = data_clean[(data_clean['price'] >= lower_bound) & 
                                  (data_clean['price'] <= upper_bound)]
            logger.info(f"Removed {initial_shape - data_clean.shape[0]} outliers")
        
        return data_clean
    
    def encode_categorical_features(self, data, fit=True):
        """
        Encode categorical features using Label Encoding.
        
        Args:
            data (pd.DataFrame): Data with categorical features
            fit (bool): Whether to fit the encoders
            
        Returns:
            pd.DataFrame: Data with encoded categorical features
        """
        data_encoded = data.copy()
        
        for col in self.categorical_columns:
            if col in data_encoded.columns:
                if fit:
                    if col not in self.label_encoders:
                        self.label_encoders[col] = LabelEncoder()
                    data_encoded[col] = self.label_encoders[col].fit_transform(data_encoded[col])
                else:
                    if col in self.label_encoders:
                        # Handle unseen categories
                        unique_values = data_encoded[col].unique()
                        for value in unique_values:
                            if value not in self.label_encoders[col].classes_:
                                # Add unseen category to encoder
                                self.label_encoders[col].classes_ = np.append(
                                    self.label_encoders[col].classes_, value
                                )
                        data_encoded[col] = self.label_encoders[col].transform(data_encoded[col])
        
        return data_encoded
    
    def scale_features(self, X_train, X_test=None, fit=True):
        """
        Scale numerical features.
        
        Args:
            X_train (pd.DataFrame): Training features
            X_test (pd.DataFrame, optional): Test features
            fit (bool): Whether to fit the scaler
            
        Returns:
            tuple: Scaled training and test features
        """
        if fit:
            X_train_scaled = self.scaler.fit_transform(X_train)
        else:
            X_train_scaled = self.scaler.transform(X_train)
        
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    def prepare_features(self, data):
        """
        Prepare features for machine learning.
        
        Args:
            data (pd.DataFrame): Processed data
            
        Returns:
            tuple: Features (X) and target (y)
        """
        # Separate features and target
        if 'price' not in data.columns:
            raise ValueError("Target column 'price' not found in data")
        
        X = data.drop('price', axis=1)
        y = data['price']
        
        return X, y
    
    def preprocess_data(self, file_path, test_size=0.2, random_state=42):
        """
        Complete preprocessing pipeline.
        
        Args:
            file_path (str): Path to the CSV file
            test_size (float): Proportion of test data
            random_state (int): Random state for reproducibility
            
        Returns:
            tuple: Preprocessed training and test data
        """
        # Load and clean data
        data = self.load_data(file_path)
        data_clean = self.clean_data(data)
        
        # Encode categorical features
        data_encoded = self.encode_categorical_features(data_clean, fit=True)
        
        # Prepare features and target
        X, y = self.prepare_features(data_encoded)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Scale features
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test, fit=True)
        
        logger.info(f"Data preprocessing completed.")
        logger.info(f"Training set shape: {X_train_scaled.shape}")
        logger.info(f"Test set shape: {X_test_scaled.shape}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test


if __name__ == "__main__":
    # Example usage
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.preprocess_data('../data/car_data.csv')
    print("Preprocessing completed successfully!")