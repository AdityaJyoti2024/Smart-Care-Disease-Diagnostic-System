import pandas as pd
import sys
import os

# Add parent directory to path to import config
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from backend.config import DIABETES_DATASET_PATH

def analyze_diabetes():
    print(f"Loading dataset from: {DIABETES_DATASET_PATH}")
    try:
        df = pd.read_csv(DIABETES_DATASET_PATH)
        print("Dataset successfully loaded.")
        print(f"Shape: {df.shape}")
        print("\nMissing Values:")
        print(df.isnull().sum())
        
        print("\nDescription:")
        print(df.describe())
        
        # Check for zero values in columns where 0 is invalid
        invalid_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        print("\nZero values count (potential missing data):")
        for col in invalid_zeros:
            count = (df[col] == 0).sum()
            print(f"{col}: {count}")
            
    except Exception as e:
        print(f"Error loading dataset: {e}")

if __name__ == "__main__":
    analyze_diabetes()
