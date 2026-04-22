import numpy as np
import lime
import lime.lime_tabular
import pandas as pd
import json

class DiabetesExplainer:
    def __init__(self, model, scaler, imputer, feature_names, ga_mask=None):
        """
        model: Trained Keras model (MLP)
        scaler: Fitted scaler (StandardScaler)
        imputer: Fitted imputer
        feature_names: List of feature names
        ga_mask: Boolean array for feature selection
        """
        self.model = model
        self.scaler = scaler
        self.imputer = imputer
        self.feature_names = feature_names
        self.ga_mask = ga_mask
        
        # We need a representative training set for LIME to initialize statistics.
        # Ideally this should be passed in, but for now we'll use a small dummy set 
        # based on standard diabetes dataset ranges to avoid loading the full dataset here.
        # Ranges: Preg(0-17), Glu(0-199), BP(0-122), Skin(0-99), Ins(0-846), BMI(0-67), DPF(0-2.4), Age(21-81)
        # This is a simplification. For production, load stats from training data.
        
        # Creating a synthetic background dataset
        np.random.seed(42)
        n_samples = 100
        self.train_data = np.zeros((n_samples, 8))
        self.train_data[:, 0] = np.random.randint(0, 15, n_samples) # Preg
        self.train_data[:, 1] = np.random.uniform(50, 200, n_samples) # Glu
        self.train_data[:, 2] = np.random.uniform(40, 100, n_samples) # BP
        self.train_data[:, 3] = np.random.uniform(10, 50, n_samples) # Skin
        self.train_data[:, 4] = np.random.uniform(0, 300, n_samples) # Ins
        self.train_data[:, 5] = np.random.uniform(18, 45, n_samples) # BMI
        self.train_data[:, 6] = np.random.uniform(0, 1.5, n_samples) # DPF
        self.train_data[:, 7] = np.random.uniform(21, 80, n_samples) # Age
        
        # Preprocess background data so LIME works in the transformed space
        # Note: LIME should ideally explain in original space, but we need a prediction function
        # that takes original data.
        
        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            self.train_data,
            feature_names=self.feature_names,
            class_names=['Non-Diabetic', 'Diabetic'],
            mode='classification',
            verbose=False
        )

    def predict_fn(self, input_data):
        """
        Wrapper prediction function for LIME.
        input_data: numpy array of shape (n_samples, n_features) in ORIGINAL scale
        """
        # 1. Handle zeros/imputation (simplified for batch)
        # In a real batch, this is complex. LIME usually perturbs valid values.
        # We assume LIME generates valid numeric inputs defined by train_data ranges.
        
        # 2. Impute (if needed) - using the passed imputer
        try:
            # imputer expects 2D array
            imputed = self.imputer.transform(input_data)
        except:
             # If simple imputer fails, just use input (LIME perturbations are dense)
             imputed = input_data
             
        # 3. Scale
        scaled = self.scaler.transform(imputed)
        
        # 4. Apply GA Mask
        if self.ga_mask is not None:
             selected_indices = [i for i, bit in enumerate(self.ga_mask) if bit == 1]
             if len(selected_indices) > 0:
                 scaled = scaled[:, selected_indices]
        
        # 5. Predict
        # Keras returns (n_samples, 1) probability of class 1
        probs_class_1 = self.model.predict(scaled, verbose=0).flatten()
        
        # LIME expects (n_samples, n_classes)
        probs_class_0 = 1 - probs_class_1
        return np.column_stack((probs_class_0, probs_class_1))

    def explain(self, input_instance):
        """
        Explain a single instance.
        input_instance: 1D numpy array of feature values (original scale)
        """
        exp = self.explainer.explain_instance(
            input_instance, 
            self.predict_fn, 
            num_features=8
        )
        # Return list of tuples [(feature_name, weight), ...]
        return exp.as_list()
