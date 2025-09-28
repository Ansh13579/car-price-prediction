"""
Utility functions for car price prediction project.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_metrics(y_true, y_pred):
    """
    Calculate regression metrics.
    
    Args:
        y_true (array-like): True values
        y_pred (array-like): Predicted values
        
    Returns:
        dict: Dictionary containing MAE, RMSE, and R² score
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2_score': r2
    }


def plot_predictions(y_true, y_pred, title="Predictions vs Actual", save_path=None):
    """
    Plot predictions vs actual values.
    
    Args:
        y_true (array-like): True values
        y_pred (array-like): Predicted values
        title (str): Plot title
        save_path (str, optional): Path to save the plot
    """
    plt.figure(figsize=(10, 8))
    
    # Scatter plot
    plt.scatter(y_true, y_pred, alpha=0.6, color='blue', s=30)
    
    # Perfect prediction line
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    # Calculate and display metrics
    metrics = calculate_metrics(y_true, y_pred)
    
    plt.xlabel('Actual Price ($)', fontsize=12)
    plt.ylabel('Predicted Price ($)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend()
    
    # Add metrics text
    textstr = f'MAE: ${metrics["mae"]:,.0f}\nRMSE: ${metrics["rmse"]:,.0f}\nR² Score: {metrics["r2_score"]:.3f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', bbox=props)
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved to {save_path}")
    
    plt.show()


def plot_residuals(y_true, y_pred, title="Residual Plot", save_path=None):
    """
    Plot residuals to check for patterns.
    
    Args:
        y_true (array-like): True values
        y_pred (array-like): Predicted values
        title (str): Plot title
        save_path (str, optional): Path to save the plot
    """
    residuals = y_true - y_pred
    
    plt.figure(figsize=(12, 5))
    
    # Residuals vs Predicted
    plt.subplot(1, 2, 1)
    plt.scatter(y_pred, residuals, alpha=0.6, color='green', s=30)
    plt.axhline(y=0, color='red', linestyle='--', linewidth=2)
    plt.xlabel('Predicted Price ($)', fontsize=12)
    plt.ylabel('Residuals ($)', fontsize=12)
    plt.title('Residuals vs Predicted', fontsize=12, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # Histogram of residuals
    plt.subplot(1, 2, 2)
    plt.hist(residuals, bins=30, alpha=0.7, color='green', edgecolor='black')
    plt.xlabel('Residuals ($)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Residuals', fontsize=12, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Residual plot saved to {save_path}")
    
    plt.show()


def plot_feature_importance(importance_scores, feature_names, title="Feature Importance", save_path=None):
    """
    Plot feature importance.
    
    Args:
        importance_scores (array-like): Feature importance scores
        feature_names (list): List of feature names
        title (str): Plot title
        save_path (str, optional): Path to save the plot
    """
    # Create DataFrame for easier handling
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance_scores
    }).sort_values('importance', ascending=True)
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(importance_df)), importance_df['importance'], color='skyblue')
    plt.yticks(range(len(importance_df)), importance_df['feature'])
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Feature importance plot saved to {save_path}")
    
    plt.show()


def compare_models(results_dict, save_path=None):
    """
    Compare multiple models' performance.
    
    Args:
        results_dict (dict): Dictionary with model names as keys and metrics as values
        save_path (str, optional): Path to save the plot
    """
    models = list(results_dict.keys())
    mae_scores = [results_dict[model]['mae'] for model in models]
    rmse_scores = [results_dict[model]['rmse'] for model in models]
    r2_scores = [results_dict[model]['r2_score'] for model in models]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # MAE comparison
    axes[0].bar(models, mae_scores, color='lightcoral')
    axes[0].set_title('Mean Absolute Error', fontweight='bold')
    axes[0].set_ylabel('MAE ($)')
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].grid(True, alpha=0.3)
    
    # RMSE comparison
    axes[1].bar(models, rmse_scores, color='lightblue')
    axes[1].set_title('Root Mean Square Error', fontweight='bold')
    axes[1].set_ylabel('RMSE ($)')
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].grid(True, alpha=0.3)
    
    # R² comparison
    axes[2].bar(models, r2_scores, color='lightgreen')
    axes[2].set_title('R² Score', fontweight='bold')
    axes[2].set_ylabel('R² Score')
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Model comparison plot saved to {save_path}")
    
    plt.show()


def create_data_summary(data):
    """
    Create a summary of the dataset.
    
    Args:
        data (pd.DataFrame): Dataset to summarize
        
    Returns:
        dict: Summary statistics
    """
    summary = {
        'shape': data.shape,
        'missing_values': data.isnull().sum().to_dict(),
        'numeric_summary': data.describe().to_dict() if data.select_dtypes(include=[np.number]).shape[1] > 0 else {},
        'categorical_summary': {}
    }
    
    # Categorical variables summary
    categorical_cols = data.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        summary['categorical_summary'][col] = {
            'unique_values': data[col].nunique(),
            'top_values': data[col].value_counts().head().to_dict()
        }
    
    return summary


def print_data_summary(data):
    """
    Print a formatted summary of the dataset.
    
    Args:
        data (pd.DataFrame): Dataset to summarize
    """
    summary = create_data_summary(data)
    
    print("="*50)
    print("DATASET SUMMARY")
    print("="*50)
    print(f"Shape: {summary['shape'][0]} rows, {summary['shape'][1]} columns")
    print()
    
    # Missing values
    print("Missing Values:")
    for col, missing in summary['missing_values'].items():
        if missing > 0:
            print(f"  {col}: {missing}")
    if all(v == 0 for v in summary['missing_values'].values()):
        print("  No missing values found")
    print()
    
    # Categorical summary
    if summary['categorical_summary']:
        print("Categorical Variables:")
        for col, info in summary['categorical_summary'].items():
            print(f"  {col}: {info['unique_values']} unique values")
            print(f"    Top values: {list(info['top_values'].keys())[:3]}")
    print()
    
    print("Numeric Variables Summary:")
    if summary['numeric_summary']:
        numeric_df = pd.DataFrame(summary['numeric_summary']).round(2)
        print(numeric_df)
    else:
        print("  No numeric variables found")


def validate_data_types(data, expected_types):
    """
    Validate data types of DataFrame columns.
    
    Args:
        data (pd.DataFrame): DataFrame to validate
        expected_types (dict): Dictionary mapping column names to expected types
        
    Returns:
        dict: Validation results
    """
    results = {
        'valid': True,
        'issues': []
    }
    
    for col, expected_type in expected_types.items():
        if col not in data.columns:
            results['valid'] = False
            results['issues'].append(f"Column '{col}' not found in data")
        elif not data[col].dtype == expected_type:
            results['valid'] = False
            results['issues'].append(f"Column '{col}' has type {data[col].dtype}, expected {expected_type}")
    
    return results


if __name__ == "__main__":
    # Example usage
    print("Car Price Prediction Utilities")
    print("This module contains utility functions for the car price prediction project.")