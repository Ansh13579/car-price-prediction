#!/usr/bin/env python3
"""
Script to make predictions using trained models.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import argparse
import logging
from src.predictor import CarPricePredictor

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_sample_input():
    """
    Create a sample input for demonstration.
    """
    sample_data = {
        'brand': 'Toyota',
        'model': 'Camry',
        'year': 2020,
        'engine_size': 2.5,
        'horsepower': 203,
        'fuel_type': 'Gasoline',
        'transmission': 'Automatic',
        'mileage': 15000
    }
    return pd.DataFrame([sample_data])


def main():
    """
    Main function for making predictions.
    """
    parser = argparse.ArgumentParser(description='Make car price predictions')
    parser.add_argument('--model', default='models/random_forest.pkl',
                       help='Path to the trained model file')
    parser.add_argument('--input', 
                       help='Path to CSV file with car data for prediction')
    parser.add_argument('--sample', action='store_true',
                       help='Use sample data for prediction')
    parser.add_argument('--output', 
                       help='Path to save predictions CSV file')
    
    args = parser.parse_args()
    
    try:
        # Check if model file exists
        if not os.path.exists(args.model):
            logger.error(f"Model file not found: {args.model}")
            logger.info("Please train a model first using: python src/train_model.py --save-models")
            sys.exit(1)
        
        # Initialize predictor
        predictor = CarPricePredictor()
        predictor.load_model(args.model)
        
        # Prepare input data
        if args.sample:
            logger.info("Using sample data for prediction...")
            input_data = create_sample_input()
        elif args.input:
            logger.info(f"Loading data from {args.input}...")
            input_data = pd.read_csv(args.input)
        else:
            logger.error("Please provide either --input file or use --sample flag")
            sys.exit(1)
        
        # Make predictions
        logger.info("Making predictions...")
        predictions = predictor.predict_batch(data=input_data)
        
        # Prepare results
        results_df = input_data.copy()
        results_df['predicted_price'] = predictions
        
        # Display results
        print("\n" + "="*80)
        print("PREDICTION RESULTS")
        print("="*80)
        
        for i, row in results_df.iterrows():
            print(f"\nCar {i+1}:")
            print(f"  Brand: {row['brand']}")
            print(f"  Model: {row['model']}")
            print(f"  Year: {row['year']}")
            print(f"  Engine Size: {row['engine_size']}L")
            print(f"  Horsepower: {row['horsepower']} HP")
            print(f"  Fuel Type: {row['fuel_type']}")
            print(f"  Transmission: {row['transmission']}")
            print(f"  Mileage: {row['mileage']:,} miles")
            print(f"  PREDICTED PRICE: ${row['predicted_price']:,.0f}")
        
        # Save results if requested
        if args.output:
            results_df.to_csv(args.output, index=False)
            logger.info(f"Predictions saved to {args.output}")
        
        logger.info("Prediction completed successfully!")
        
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()