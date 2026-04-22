#!/bin/bash

# Activate virtual environment
source venv/bin/activate

echo "==============================================="
echo "   Smart-Care Model Training Pipeline"
echo "==============================================="

# 1. Diabetes Pipeline
echo "\n[1/5] Preprocessing Diabetes Data..."
python3 models/training/preprocess_diabetes.py

echo "\n[2/5] Running Genetic Algorithm (Feature Selection)..."
# This might take some time. 
python3 models/training/ga_optimizer.py

echo "\n[3/5] Training Diabetes Neural Network..."
python3 models/training/train_diabetes.py

# 2. Skin Disease Pipeline
echo "\n[4/5] Organizing Skin Dataset..."
python3 models/training/organize_skin_data.py

echo "\n[5/5] Training Skin Disease CNN (MobileNetV2)..."
# Note: This will take a significant amount of time without a GPU
python3 models/training/train_skin.py

echo "\n==============================================="
echo "   Training Complete! Models saved to models/"
echo "==============================================="
