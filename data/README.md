# Car Price Prediction Dataset

## Overview
This directory contains the dataset used for training the car price prediction models.

## Files
- `car_data.csv` - Main dataset with 50 car records

## Dataset Description

### Features:
1. **brand** (categorical) - Car manufacturer (Toyota, Honda, BMW, etc.)
2. **model** (categorical) - Car model name
3. **year** (numerical) - Manufacturing year (2018-2021)
4. **engine_size** (numerical) - Engine displacement in liters
5. **horsepower** (numerical) - Engine power output
6. **fuel_type** (categorical) - Fuel type (Gasoline, Diesel, Hybrid, Electric)
7. **transmission** (categorical) - Transmission type (Manual, Automatic, CVT)
8. **mileage** (numerical) - Number of miles driven

### Target Variable:
- **price** (numerical) - Car price in USD

## Dataset Statistics:
- **Total Records**: 50
- **Features**: 8
- **Missing Values**: None
- **Price Range**: $17,000 - $75,000

## Data Quality:
- No missing values
- Balanced representation across different car types
- Includes various fuel types: Gasoline (76%), Electric (10%), Hybrid (14%)
- Multiple transmission types: Automatic (68%), Manual (8%), CVT (24%)

## Usage:
```python
import pandas as pd
data = pd.read_csv('data/car_data.csv')
```

## Sample Records:
```csv
brand,model,year,engine_size,horsepower,fuel_type,transmission,mileage,price
Toyota,Camry,2020,2.5,203,Gasoline,Automatic,15000,25000
Tesla,Model 3,2020,0.0,283,Electric,Automatic,25000,35000
Toyota,Prius,2020,1.8,121,Hybrid,CVT,30000,22000
```