"""
Task 2: House Price Prediction using Linear Regression
Author: SNEHIL SOMANJAY
Date: January 2026

Predicts house prices based on features like rooms, size, location etc.
Note: Uses synthetic data for demo - can be replaced with real Kaggle dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

def create_dataset(n_samples=1000):
    # creating synthetic dataset for demonstration
    # for real use: df = pd.read_csv('house_prices.csv')
    
    print("=" * 80)
    print("Creating Dataset...")
    print("=" * 80)
    print("\nUsing synthetic data for demo")
    print("For real dataset from Kaggle, replace this function\n")
    
    np.random.seed(42)
    
    # generate features
    num_rooms = np.random.randint(1, 8, n_samples)
    num_bedrooms = np.random.randint(1, 6, n_samples)
    num_bathrooms = np.random.randint(1, 5, n_samples)
    size_sqft = np.random.randint(500, 5000, n_samples)
    age_years = np.random.randint(0, 100, n_samples)
    lot_size = np.random.randint(1000, 20000, n_samples)
    location = np.random.choice(['Urban', 'Suburban', 'Rural'], n_samples)
    garage_spaces = np.random.randint(0, 4, n_samples)
    has_pool = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    has_fireplace = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
    
    # creating realistic prices
    location_multiplier = {'Urban': 1.3, 'Suburban': 1.0, 'Rural': 0.7}
    location_factor = np.array([location_multiplier[loc] for loc in location])
    
    base_price = (
        size_sqft * 100 +
        num_bedrooms * 15000 +
        num_bathrooms * 10000 +
        num_rooms * 5000 +
        garage_spaces * 8000 +
        has_pool * 20000 +
        has_fireplace * 5000 +
        lot_size * 2 -
        age_years * 1000
    )
    
    price = base_price * location_factor + np.random.normal(0, 30000, n_samples)
    price = np.maximum(price, 50000)
    
    df = pd.DataFrame({
        'NumRooms': num_rooms,
        'NumBedrooms': num_bedrooms,
        'NumBathrooms': num_bathrooms,
        'SizeSquareFeet': size_sqft,
        'AgeYears': age_years,
        'LotSize': lot_size,
        'Location': location,
        'GarageSpaces': garage_spaces,
        'HasPool': has_pool,
        'HasFireplace': has_fireplace,
        'Price': price
    })
    
    print(f"Dataset created: {n_samples} samples, {len(df.columns)} features")
    return df

def explore_data(df):
    print("\n" + "=" * 80)
    print("Exploring Data...")
    print("=" * 80)
    
    print("\nShape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    
    print("\nInfo:")
    print(df.info())
    
    print("\nStatistics:")
    print(df.describe())
    
    print("\nMissing values:")
    print(df.isnull().sum())
    
    # visualizations
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # price distribution
    axes[0, 0].hist(df['Price'], bins=30, color='skyblue', edgecolor='black')
    axes[0, 0].set_xlabel('Price ($)', fontweight='bold')
    axes[0, 0].set_ylabel('Frequency', fontweight='bold')
    axes[0, 0].set_title('House Price Distribution', fontweight='bold')
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # price vs size
    axes[0, 1].scatter(df['SizeSquareFeet'], df['Price'], alpha=0.5, color='green')
    axes[0, 1].set_xlabel('Size (sqft)', fontweight='bold')
    axes[0, 1].set_ylabel('Price ($)', fontweight='bold')
    axes[0, 1].set_title('Price vs Size', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # price by location
    location_prices = df.groupby('Location')['Price'].mean().sort_values()
    axes[1, 0].barh(range(len(location_prices)), location_prices.values, color='coral')
    axes[1, 0].set_yticks(range(len(location_prices)))
    axes[1, 0].set_yticklabels(location_prices.index)
    axes[1, 0].set_xlabel('Avg Price ($)', fontweight='bold')
    axes[1, 0].set_title('Price by Location', fontweight='bold')
    axes[1, 0].grid(axis='x', alpha=0.3)
    
    # correlation
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlation = df[numeric_cols].corr()
    sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, ax=axes[1, 1], cbar_kws={"shrink": 0.8})
    axes[1, 1].set_title('Correlation Matrix', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('house_price_exploration.png', dpi=300, bbox_inches='tight')
    print("\nExploration plot saved!")
    plt.show()

def preprocess_data(df):
    print("\n" + "=" * 80)
    print("Preprocessing...")
    print("=" * 80)
    
    df_processed = df.copy()
    
    # check missing values
    if df_processed.isnull().sum().sum() > 0:
        print("\nFilling missing values...")
        df_processed = df_processed.fillna(df_processed.median(numeric_only=True))
        print("Done!")
    else:
        print("\nNo missing values")
    
    # encode location
    print("\nEncoding categorical variables...")
    le = LabelEncoder()
    df_processed['Location_Encoded'] = le.fit_transform(df_processed['Location'])
    print(f"Location mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    # prepare features
    feature_columns = [
        'NumRooms', 'NumBedrooms', 'NumBathrooms', 'SizeSquareFeet', 
        'AgeYears', 'LotSize', 'Location_Encoded', 'GarageSpaces', 
        'HasPool', 'HasFireplace'
    ]
    
    X = df_processed[feature_columns]
    y = df_processed['Price']
    
    print(f"\nFeatures: {len(feature_columns)}")
    print(f"Target: Price")
    
    return X, y, feature_columns

def train_model(X, y):
    print("\n" + "=" * 80)
    print("Training Model...")
    print("=" * 80)
    
    # split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nTrain size: {len(X_train)}")
    print(f"Test size: {len(X_test)}")
    
    # scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\nScaling done")
    
    # train
    print("\nTraining linear regression...")
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    print("Training complete!")
    
    return model, scaler, X_train_scaled, X_test_scaled, y_train, y_test

def evaluate_model(model, X_train, X_test, y_train, y_test, feature_columns):
    print("\n" + "=" * 80)
    print("Evaluating Model...")
    print("=" * 80)
    
    # predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # metrics
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    
    print("\nTRAINING SET:")
    print(f"   R2 Score: {train_r2:.4f}")
    print(f"   RMSE: ${train_rmse:,.2f}")
    print(f"   MAE: ${train_mae:,.2f}")
    
    print("\nTEST SET:")
    print(f"   R2 Score: {test_r2:.4f}")
    print(f"   RMSE: ${test_rmse:,.2f}")
    print(f"   MAE: ${test_mae:,.2f}")
    
    # feature importance
    print("\nFEATURE IMPORTANCE:")
    coefficients = pd.DataFrame({
        'Feature': feature_columns,
        'Coefficient': model.coef_
    }).sort_values('Coefficient', key=abs, ascending=False)
    
    print(coefficients.to_string(index=False))
    
    # plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # actual vs predicted - train
    axes[0, 0].scatter(y_train, y_train_pred, alpha=0.5, color='blue')
    axes[0, 0].plot([y_train.min(), y_train.max()], 
                    [y_train.min(), y_train.max()], 'r--', lw=2)
    axes[0, 0].set_xlabel('Actual Price', fontweight='bold')
    axes[0, 0].set_ylabel('Predicted Price', fontweight='bold')
    axes[0, 0].set_title(f'Training: Actual vs Predicted (R2={train_r2:.4f})', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # actual vs predicted - test
    axes[0, 1].scatter(y_test, y_test_pred, alpha=0.5, color='green')
    axes[0, 1].plot([y_test.min(), y_test.max()], 
                    [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0, 1].set_xlabel('Actual Price', fontweight='bold')
    axes[0, 1].set_ylabel('Predicted Price', fontweight='bold')
    axes[0, 1].set_title(f'Test: Actual vs Predicted (R2={test_r2:.4f})', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # residuals - train
    train_residuals = y_train - y_train_pred
    axes[1, 0].scatter(y_train_pred, train_residuals, alpha=0.5, color='blue')
    axes[1, 0].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1, 0].set_xlabel('Predicted Price', fontweight='bold')
    axes[1, 0].set_ylabel('Residuals', fontweight='bold')
    axes[1, 0].set_title('Training Residuals', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # residuals - test
    test_residuals = y_test - y_test_pred
    axes[1, 1].scatter(y_test_pred, test_residuals, alpha=0.5, color='green')
    axes[1, 1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1, 1].set_xlabel('Predicted Price', fontweight='bold')
    axes[1, 1].set_ylabel('Residuals', fontweight='bold')
    axes[1, 1].set_title('Test Residuals', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
    print("\nEvaluation plot saved!")
    plt.show()
    
    # feature importance plot
    plt.figure(figsize=(10, 6))
    colors = ['green' if x > 0 else 'red' for x in coefficients['Coefficient']]
    plt.barh(range(len(coefficients)), coefficients['Coefficient'], color=colors, edgecolor='black')
    plt.yticks(range(len(coefficients)), coefficients['Feature'])
    plt.xlabel('Coefficient', fontweight='bold')
    plt.title('Feature Importance', fontweight='bold')
    plt.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    print("Feature importance plot saved!")
    plt.show()

def sample_predictions(model, scaler, feature_columns):
    print("\n" + "=" * 80)
    print("Sample Predictions...")
    print("=" * 80)
    
    # sample houses
    samples = pd.DataFrame({
        'NumRooms': [5, 3, 7],
        'NumBedrooms': [3, 2, 4],
        'NumBathrooms': [2, 1, 3],
        'SizeSquareFeet': [2000, 1200, 3500],
        'AgeYears': [10, 30, 5],
        'LotSize': [8000, 5000, 15000],
        'Location_Encoded': [1, 2, 0],  # 0=Rural, 1=Suburban, 2=Urban
        'GarageSpaces': [2, 1, 3],
        'HasPool': [1, 0, 1],
        'HasFireplace': [1, 0, 1]
    })
    
    locations = {0: 'Rural', 1: 'Suburban', 2: 'Urban'}
    
    # scale and predict
    samples_scaled = scaler.transform(samples)
    predictions = model.predict(samples_scaled)
    
    print("\nPredictions for sample houses:\n")
    for i, (idx, row) in enumerate(samples.iterrows()):
        print(f"House {i+1}:")
        print(f"  Location: {locations[row['Location_Encoded']]}")
        print(f"  Bedrooms: {row['NumBedrooms']}, Bathrooms: {row['NumBathrooms']}")
        print(f"  Size: {row['SizeSquareFeet']:,} sqft")
        print(f"  Age: {row['AgeYears']} years")
        print(f"  Pool: {'Yes' if row['HasPool'] else 'No'}")
        print(f"  Predicted Price: ${predictions[i]:,.2f}")
        print()

# main
if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("HOUSE PRICE PREDICTION")
    print("=" * 80)
    
    df = create_dataset(n_samples=1000)
    
    explore_data(df)
    
    X, y, features = preprocess_data(df)
    
    model, scaler, X_train, X_test, y_train, y_test = train_model(X, y)
    
    evaluate_model(model, X_train, X_test, y_train, y_test, features)
    
    sample_predictions(model, scaler, features)
    
    print("\n" + "=" * 80)
    print("MODEL COMPLETE!")
    print("=" * 80)
    print("\nGenerated files:")
    print("  - house_price_exploration.png")
    print("  - model_evaluation.png")
    print("  - feature_importance.png")
    print("\nTo use real Kaggle data:")
    print("  1. Download dataset")
    print("  2. Replace create_dataset() with pd.read_csv()")
    print("  3. Adjust features as needed")
    print("\n" + "=" * 80)
