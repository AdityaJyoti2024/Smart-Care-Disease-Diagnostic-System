import pandas as pd
import os
import sys

# Add parent directory to path to import config
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from backend.config import SKIN_DATASET_PATH

def analyze_skin():
    print(f"Loading skin dataset from: {SKIN_DATASET_PATH}")
    metadata_path = os.path.join(SKIN_DATASET_PATH, 'HAM10000_metadata.csv')
    
    try:
        df = pd.read_csv(metadata_path)
        print("Metadata successfully loaded.")
        print(f"Shape: {df.shape}")
        print("\nColumns:")
        print(df.columns)
        
        print("\nDisease Counts:")
        print(df['dx'].value_counts())
        
        # Check image directories
        part1_dir = os.path.join(SKIN_DATASET_PATH, 'HAM10000_images_part_1')
        part2_dir = os.path.join(SKIN_DATASET_PATH, 'HAM10000_images_part_2')
        
        count1 = len(os.listdir(part1_dir)) if os.path.exists(part1_dir) else 0
        count2 = len(os.listdir(part2_dir)) if os.path.exists(part2_dir) else 0
        
        print(f"\nImages in Part 1: {count1}")
        print(f"Images in Part 2: {count2}")
        print(f"Total Images: {count1 + count2}")
        
    except Exception as e:
        print(f"Error loading skin dataset: {e}")

if __name__ == "__main__":
    analyze_skin()
