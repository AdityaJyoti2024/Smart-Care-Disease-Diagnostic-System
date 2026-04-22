import numpy as np
import os
import sys
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import joblib

# Add parent directory to path to import config
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from backend.config import MODEL_DIR, DIABETES_MODEL_PATH

def train_diabetes_model():
    print("Training Diabetes Neural Network...")
    
    processed_dir = os.path.join(MODEL_DIR, 'processed')
    X_train = np.load(os.path.join(processed_dir, 'X_train.npy'))
    y_train = np.load(os.path.join(processed_dir, 'y_train.npy'))
    X_test = np.load(os.path.join(processed_dir, 'X_test.npy'))
    y_test = np.load(os.path.join(processed_dir, 'y_test.npy'))
    
    # Load selected feature mask if available, else use all
    mask_path = os.path.join(processed_dir, 'selected_feature_mask.npy')
    if os.path.exists(mask_path):
        mask = np.load(mask_path)
        print(f"Using features mask: {mask}")
        selected_indices = [i for i, bit in enumerate(mask) if bit == 1]
        
        # If no features selected (unlikely but possible), use all
        if len(selected_indices) == 0:
            print("No features selected by GA. Using all features.")
        else:
            X_train = X_train[:, selected_indices]
            X_test = X_test[:, selected_indices]
            print(f"Selected {len(selected_indices)} features.")
    else:
        print("No GA mask found. Using all features.")
        
    # Build Model
    model = Sequential([
        Dense(32, activation='relu', input_shape=(X_train.shape[1],)),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dropout(0.1),
        Dense(8, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    # Checkpoints and Early Stopping
    checkpoint = ModelCheckpoint(str(DIABETES_MODEL_PATH), monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    print("Starting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=100,
        batch_size=32,
        callbacks=[checkpoint, early_stopping],
        verbose=1
    )
    
    # Evaluate
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {accuracy*100:.2f}%")

if __name__ == "__main__":
    train_diabetes_model()
