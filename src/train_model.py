#!/usr/bin/env python3
"""
Main script to train car price prediction models.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model_trainer import CarPricePredictor
import argparse
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def main():
    """
    Main function to train models.
    """
    parser = argparse.ArgumentParser(description='Train car price prediction models')
    parser.add_argument('--data', default='data/car_data.csv', 
                       help='Path to the training data CSV file')
    parser.add_argument('--save-models', action='store_true',
                       help='Save trained models to disk')
    
    args = parser.parse_args()
    
    try:
        # Initialize predictor
        predictor = CarPricePredictor()
        
        # Train all models
        logger.info("Starting model training...")
        results = predictor.train_all_models(args.data)
        
        # Get best model
        best_model_name, best_model = predictor.get_best_model()
        
        # Save models if requested
        if args.save_models:
            logger.info("Saving models...")
            for model_name in predictor.trained_models.keys():
                model_path = f'models/{model_name}.pkl'
                predictor.save_model(model_name, model_path)
        
        # Print results summary
        print("\n" + "="*60)
        print("TRAINING RESULTS SUMMARY")
        print("="*60)
        
        for model_name, metrics in results.items():
            print(f"\n{model_name.upper()}:")
            print(f"  MAE:      ${metrics['mae']:,.2f}")
            print(f"  RMSE:     ${metrics['rmse']:,.2f}")
            print(f"  R² Score: {metrics['r2_score']:.4f}")
        
        print(f"\nBEST MODEL: {best_model_name.upper()}")
        print(f"R² Score: {results[best_model_name]['r2_score']:.4f}")
        
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Error during training: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()