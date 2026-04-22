# Smart-Care: Research-Grade Diagnostic System Report

## 1. Project Overview
**Smart-Care** is an advanced AI-powered clinical decision support system designed to diagnose **Diabetes** and **Skin Diseases**. It goes beyond simple prediction by incorporating **Explainable AI (XAI)**, **Uncertainty Estimation**, and **Multi-Modal Risk Fusion** to provide transparent, reliable, and actionable medical insights.

---

## 2. AI Models & Architecture

### A. Diabetes Prediction (Tabular Data)
*   **Model Architecture:** Multi-Layer Perceptron (MLP) Neural Network.
    *   **Structure:** Input Layer -> Dense(32, ReLU) -> Dropout(0.2) -> Dense(16, ReLU) -> Dropout(0.1) -> Dense(8, ReLU) -> Output(1, Sigmoid).
*   **Optimization:** **Genetic Algorithm (GA)** is used for Feature Selection to identify the most critical health indicators (e.g., Glucose, BMI) and reduce noise.
*   **Explainability:** **LIME (Local Interpretable Model-agnostic Explanations)** analyzes feature contributions for each patient (e.g., "High Glucose increased risk by 25%").
*   **Uncertainty:** **Monte-Carlo Dropout** runs multiple forward passes during inference to estimate the model's confidence variance.

### B. Skin Disease Classification (Image Data)
*   **Model Architecture:** **MobileNetV2** (Convolutional Neural Network).
    *   **Technique:** **Transfer Learning** (Pre-trained on ImageNet).
    *   **Custom Head:** GlobalAveragePooling2D -> Dense(128, ReLU) -> Dropout(0.3) -> Softmax Output (7 Classes: Melanoma, Basal Cell Carcinoma, etc.).
*   **Explainability:** **Grad-CAM (Gradient-weighted Class Activation Mapping)** generates heatmaps to visualize which regions of the skin lesion the model focused on for its diagnosis.

### C. Multi-Modal Fusion Engine
*   **Methodology:** **Fuzzy Logic System**.
*   **Function:** Combines outputs from the Diabetes Model, Skin Model, and patient demographics (BMI, Age) into a single "Unified Health Score".
*   **Logic:** Uses linguistic variables (e.g., "High Risk", "Senior") and sets of rules (e.g., `IF Diabetes is High AND Skin is Malignant THEN Risk is Critical`) to handle clinical ambiguity.

---

## 3. Key Features

1.  **Dual-Disease Diagnosis:** Simultaneous screening for metabolic (Diabetes) and dermatological (Skin Cancer) conditions.
2.  **Explainable AI (Research-Grade):**
    *   Visual Heatmaps for images.
    *   Feature Importance Charts for clinical data.
3.  **Reliability Metrics:**
    *   **Confidence Scores:** "89.5% sure".
    *   **Uncertainty estimation:** "±4.2% variance".
    *   **Inference Latency:** Real-time performance tracking (e.g., `0.045s`).
4.  **Clinical Recommendation Engine:** Auto-generates medical advice based on risk levels (e.g., "Consult Dermatologist", "Lifestyle Changes").
5.  **Patient History Tracking:**
    *   Temporal database to track patient health over time.
    *   Interactive trend graphs for Risk Scores and Probabilities.
6.  **Ethical AI Layer:** Built-in disclaimers and safety guidelines for research use.

---

## 4. Technology Stack & Database

### Backend
*   **Framework:** **FastAPI** (Python) for high-performance impact.
*   **AI/ML Libraries:** TensorFlow/Keras, Scikit-learn, NumPy, OpenCV, DEAP (Genetic Algorithms).
*   **XAI Libraries:** LIME, tf-keras-vis (Grad-CAM logic).

### Frontend
*   **Interface:** HTML5, JavaScript (ES6+).
*   **Styling:** Tailwind CSS (Modern, Responsive UI).
*   **Visualization:** Chart.js (History Graphs).

### Database
*   **System:** **SQLite** (`smart_care.db`).
*   **Schema:**
    *   `patients`: Stores patient ID and demographics.
    *   `records`: Stores time-series data of predictions, risk scores, and recommendations.
*   **Why SQLite?** Lightweight, serverless, and perfect for embedded/local research deployments.

---

## 5. Methodology & Workflow

1.  **Data Preprocessing:**
    *   **Imputation:** Filling missing medical values using Median strategy.
    *   **Scaling:** Standardizing inputs for Neural Network stability.
    *   **Augmentation:** Rotating/flipping skin images to improve CNN robustness.
2.  **Feature Optimization:** The Genetic Algorithm evolves a population of binary masks over generations to select the optimal subset of features that maximizes calculation accuracy.
3.  **Model Training:**
    *   Diabetes Model trains on `diabetes.csv` with Early Stopping.
    *   Skin Model fine-tunes MobileNetV2 on the `HAM10000` dataset.
4.  **Inference Pipeline:**
    *   User inputs data -> Preprocessing -> Model Prediction -> **XAI Generation** -> **Uncertainty Calculation** -> **Fuzzy Fusion** -> **Recommendation Mapping** -> **Database Save** -> **UI Response**.
