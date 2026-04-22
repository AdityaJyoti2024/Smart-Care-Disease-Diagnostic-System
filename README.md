# Smart-Care: AI-Powered Multi-Modal Disease Diagnostic System

Smart-Care is a comprehensive healthcare web application that uses Artificial Intelligence to diagnose diseases and assess health risks.

## Features

1.  **Skin Disease Detection**: Uses a Convolutional Neural Network (MobileNetV2) to classify skin lesions into 7 categories (e.g., Melanoma, Nevus) and estimates severity.
2.  **Diabetes Prediction**: Uses a Neural Network (MLP) optimized with a Genetic Algorithm (GA) for feature selection to predict diabetes likelihood.
3.  **Fuzzy Risk Assessment**: Integrates diabetes probability, skin disease severity, BMI, and Age using Fuzzy Logic to provide a Clinical Risk Assessment (Low, Medium, High).

## Tech Stack

*   **Backend**: FastAPI (Python)
*   **Frontend**: HTML5, Tailwind CSS, JavaScript
*   **AI/ML**: TensorFlow/Keras, Scikit-learn, DEAP (Genetic Algorithm), Scikit-Fuzzy
*   **Data Processing**: Pandas, NumPy

## Project Structure

```
Smart-Care/
├── backend/
│   ├── app.py              # Main Application Entry Point
│   ├── api.py              # API Routes and Logic
│   ├── schemas.py          # Pydantic Models
│   └── config.py           # Configuration
├── frontend/
│   ├── templates/          # HTML Templates
│   └── static/             # Static Assets
├── models/
│   ├── training/           # Training Scripts
│   └── processed/          # Processed Data & Feature Masks
├── data/
│   └── uploads/            # User uploaded images
├── utils/
│   └── fuzzy_logic.py      # Fuzzy Inference System
└── requirements.txt
```

## Setup & Installation

1.  **Create Virtual Environment**:
    ```bash
    cd Smart-Care
    python3 -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Train Models**:
    *   **Diabetes Model**: (Training takes ~1 min)
        ```bash
        python models/training/train_diabetes.py
        ```
    *   **Skin Disease Model**: (Training takes ~30 mins on CPU. **Currently Running in Background**)
        ```bash
        python models/training/train_skin.py
        ```

## Running the Application

Start the web server:
```bash
uvicorn backend.app:app --reload
```

Open your browser and navigate to: `http://127.0.0.1:8000`

## Usage

1.  **Skin Diagnosis**: Upload an image of a skin lesion. The system will classify it and show the confidence score.
2.  **Diabetes Check**: Enter clinical values (Glucose, BMI, etc.). The system will predict probability.
3.  **Risk Assessment**: Click "Calculate Overall Risk" to get a fused risk score based on all inputs.

## Disease Details

| Abbreviation | Full Name | Risk Level |
| :--- | :--- | :--- |
| **akiec** | Actinic Keratosis | High (Malignant Potential) |
| **bcc** | Basal Cell Carcinoma | High (Malignant) |
| **bkl** | Benign Keratosis | Low/Medium (Benign) |
| **df** | Dermatofibroma | Low/Medium (Benign) |
| **mel** | Melanoma | High (Malignant) |
| **nv** | Nevus (Mole) | Low/Medium (Benign) |
| **vasc** | Vascular Lesion | Low/Medium (Benign) |


## Research-Grade Enhancements Roadmap

The following advanced features are planned to upgrade Smart-Care into a clinically-aware AI decision support system:

### 1. Explainable AI (XAI)
- **Grad-CAM**: Heatmaps for skin disease images to show lesion areas influencing the prediction.
- **SHAP/LIME**: Feature importance visualization for diabetes prediction to explain *why* a risk score was given.
- **Natural Language Explanations**: Automated generation of clinical reasoning text.

### 2. Uncertainty Estimation & Calibration
- **Probability Distribution**: Display full class probabilities, not just the top class.
- **Confidence Calibration**: Reliability scores to flag uncertain predictions that need expert review.
- **Monte-Carlo Dropout**: Bayesian uncertainty estimation for robust clinical trust.

### 3. Clinical Recommendation Engine
- **Actionable Guidance**: Map risk levels to specific medical advice (e.g., "Routine Monitor" vs "Urgent Biopsy").
- **Triage Support**: Assist doctors in prioritizing high-risk cases.

### 4. Multi-Modal Fusion
- **Unified Risk Score**: Combine Skin Analysis + Diabetes Risk + Patient History into a single "Smart-Care Health Score".
- **Cross-Modality Correlation**: Analyze how diabetes status affects skin disease severity.

### 5. Patient History & Temporal Tracking
- **longitudinal Data**: Track lesion progression over time (size, color changes).
- **Trend Analysis**: Visual graphs of diabetes risk factors over months/years.

### 6. Real-World Metrics
- **Performance**: Inference time latency, API response time, and model memory footprint.
- **Ethics**: Clinical disclaimers and responsible AI usage guidelines.
