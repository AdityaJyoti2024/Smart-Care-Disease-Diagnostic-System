import pandas as pd
import os
import sys
import shutil
from sklearn.model_selection import train_test_split

# Add parent directory to path to import config
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from backend.config import SKIN_DATASET_PATH, BASE_DIR

def organize_skin_data():
    print("Organizing Skin Dataset...")
    metadata_path = os.path.join(SKIN_DATASET_PATH, 'HAM10000_metadata.csv')
    df = pd.read_csv(metadata_path)
    
    # Create symlink directory structure
    processed_skin_dir = os.path.join(BASE_DIR, 'data', 'processed_skin')
    if os.path.exists(processed_skin_dir):
        print(f"Directory {processed_skin_dir} already exists. Skipping.")
        return

    os.makedirs(processed_skin_dir, exist_ok=True)
    
    train_dir = os.path.join(processed_skin_dir, 'train')
    val_dir = os.path.join(processed_skin_dir, 'val')
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    
    # Get image paths
    part1_dir = os.path.join(SKIN_DATASET_PATH, 'HAM10000_images_part_1')
    part2_dir = os.path.join(SKIN_DATASET_PATH, 'HAM10000_images_part_2')
    
    image_paths = {}
    for filename in os.listdir(part1_dir):
        image_paths[os.path.splitext(filename)[0]] = os.path.join(part1_dir, filename)
    for filename in os.listdir(part2_dir):
        image_paths[os.path.splitext(filename)[0]] = os.path.join(part2_dir, filename)
        
    # Split data
    y = df['dx']
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=y)
    
    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    
    def link_images(subset_df, target_dir):
        print(f"Processing {target_dir}...")
        for _, row in subset_df.iterrows():
            img_id = row['image_id']
            label = row['dx']
            
            if img_id not in image_paths:
                print(f"Warning: Image {img_id} not found.")
                continue
                
            src_path = image_paths[img_id]
            dst_folder = os.path.join(target_dir, label)
            os.makedirs(dst_folder, exist_ok=True)
            
            dst_path = os.path.join(dst_folder, f"{img_id}.jpg")
            
            try:
                os.symlink(src_path, dst_path)
            except FileExistsError:
                pass
            except Exception as e:
                print(f"Error linking {src_path} to {dst_path}: {e}")

    link_images(train_df, train_dir)
    link_images(val_df, val_dir)
    print("Skin dataset organization complete.")

if __name__ == "__main__":
    organize_skin_data()
