import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data Paths
DIABETES_DATASET_PATH = "/Volumes/AdityaOne/Python/Collage_project/Diabetes-Prediction/datasets/diabetes.csv"
SKIN_DATASET_PATH = "/Volumes/AdityaOne/Python/Collage_project/skin-database/archive (1)"

# Model Paths
MODEL_DIR = BASE_DIR / "models"
DIABETES_MODEL_PATH = MODEL_DIR / "diabetes_model.h5"
SKIN_MODEL_PATH = MODEL_DIR / "skin_model.h5"

# Uploads
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
