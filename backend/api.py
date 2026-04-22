from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import numpy as np
import os
import time
import shutil
import tensorflow as tf
import joblib
from PIL import Image
from .schemas import DiabetesInput, DiabetesPrediction, SkinPrediction, RiskAssessmentInput, RiskAssessmentOutput
from .config import DIABETES_MODEL_PATH, SKIN_MODEL_PATH, MODEL_DIR, UPLOAD_DIR
from utils.fuzzy_logic import MultiModalFusionSystem
from utils.recommendations import get_diabetes_recommendation, get_skin_recommendation, get_overall_risk_recommendation
from utils.database import init_db, save_record, get_patient_history

router = APIRouter()

# Load Models & Scalers (Lazy loading or global)
diabetes_model = None
skin_model = None
scaler = None
imputer = None
fuzzy_sys = MultiModalFusionSystem()
ga_mask = None
diabetes_explainer = None

def load_models():
    global diabetes_model, skin_model, scaler, imputer, ga_mask
    try:
        if os.path.exists(DIABETES_MODEL_PATH):
            diabetes_model = tf.keras.models.load_model(DIABETES_MODEL_PATH)
            print("Diabetes model loaded.")
        
        if os.path.exists(SKIN_MODEL_PATH):
            skin_model = tf.keras.models.load_model(SKIN_MODEL_PATH)
            print("Skin model loaded.")
            
        processed_dir = os.path.join(MODEL_DIR, 'processed')
        scaler_path = os.path.join(processed_dir, 'scaler.joblib')
        imputer_path = os.path.join(processed_dir, 'imputer.joblib')
        mask_path = os.path.join(processed_dir, 'selected_feature_mask.npy')
        
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
        if os.path.exists(imputer_path):
            imputer = joblib.load(imputer_path)
        if os.path.exists(mask_path):
            ga_mask = np.load(mask_path)
            
        # Initialize Explainer if components are ready
        if diabetes_model and scaler and imputer:
            from utils.explainability import DiabetesExplainer
            feature_names = [
                'Pregnancies', 'Glucose', 'BloodPressure', 
                'SkinThickness', 'Insulin', 'BMI', 
                'DiabetesPedigreeFunction', 'Age'
            ]
            global diabetes_explainer
            diabetes_explainer = DiabetesExplainer(diabetes_model, scaler, imputer, feature_names, ga_mask=ga_mask)
            print("Diabetes Explainer initialized.")
            
        # Initialize Database
        init_db()
            
    except Exception as e:
        print(f"Error loading models: {e}")

# Initialize models on startup
print("Initializing API...")
# load_models() # Call explicitly in startup event to avoid import blocking
print("API Initialized (Lazy loading models)")

@router.post("/predict-diabetes", response_model=DiabetesPrediction)
async def predict_diabetes(data: DiabetesInput):
    start_time = time.time()
    if not diabetes_model or not scaler or not imputer:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    # Prepare input
    # Order matches the dataset columns
    input_list = [
        data.Pregnancies, data.Glucose, data.BloodPressure, 
        data.SkinThickness, data.Insulin, data.BMI, 
        data.DiabetesPedigreeFunction, data.Age
    ]
    
    input_arr = np.array([input_list])
    
    # Replace 0s for specific cols (same as preprocessing)
    # Indices: 1 (Glucose), 2 (BP), 3 (Skin), 4 (Insulin), 5 (BMI)
    for i in [1, 2, 3, 4, 5]:
        if input_arr[0][i] == 0:
            input_arr[0][i] = np.nan
            
    # Impute
    input_arr = imputer.transform(input_arr)
    
    # Scale
    input_arr = scaler.transform(input_arr)
    
    # Apply GA Mask
    if ga_mask is not None:
        selected_indices = [i for i, bit in enumerate(ga_mask) if bit == 1]
        if len(selected_indices) > 0:
            input_arr = input_arr[:, selected_indices]
            
    # Predict with Uncertainty (Monte-Carlo Dropout)
    # Perform multiple forward passes with dropout enabled
    n_iter = 20
    mc_preds = []
    
    # We need to use the model call with training=True to enable dropout
    # input_arr is (1, 7) or (1, 8)
    # We can tile the input to run as a batch for efficiency
    tiled_input = np.tile(input_arr, (n_iter, 1))
    
    # Run batch prediction with training=True
    # Note: model(x, training=True) returns a Tensor
    mc_probs = diabetes_model(tiled_input, training=True)
    
    # Calculate statistics
    mean_prob = float(np.mean(mc_probs))
    uncertainty = float(np.std(mc_probs))
    
    prob = mean_prob # Use the improved mean prediction
    is_diabetic = prob > 0.5
    
    # Generate Explanation
    explanation = None
    try:
        # We need to construct the input array in ORIGINAL scale for LIME
        # The input_list created above is raw data
        explainer_input = np.array(input_list)
        
        # Explain
        # Note: In production, we should instantiate explainer ONCE globally, not per request
        # But since it's light (using dummy data), it's okay for now.
        # Better: use the global 'diabetes_explainer' if available
        if diabetes_explainer:
            explanation = diabetes_explainer.explain(explainer_input)
            
    except Exception as e:
        print(f"LIME Error: {e}")
        explanation = None

    # Get Recommendation
    rec = get_diabetes_recommendation(is_diabetic, prob, data.Age, data.BMI)

    end_time = time.time()
    latency = end_time - start_time

    return DiabetesPrediction(
        is_diabetic=is_diabetic,
        probability=prob,
        input_data=data.dict(),
        explanation=explanation,
        uncertainty=uncertainty,
        recommendation=rec,
        inference_time=latency
    )

SKIN_CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
# Mapping for risk (simple heuristic)
# nv (nevus), bkl (benign keratosis), df (dermatofibroma), vasc (vascular) -> Low/Medium
# mel (melanoma), bcc (basal cell carcinoma), akiec (actinic keratosis) -> High
SKIN_SEVERITY_MAP = {
    'nv': 0.1, 'bkl': 0.2, 'df': 0.2, 'vasc': 0.3, # Benign/Low risk
    'bcc': 0.7, 'akiec': 0.8, 'mel': 1.0 # Malignant/High Risk
}

@router.post("/predict-skin", response_model=SkinPrediction)
async def predict_skin(file: UploadFile = File(...)):
    start_time = time.time()
    if not skin_model:
        raise HTTPException(status_code=503, detail="Skin model not loaded")
    
    filename = file.filename
    file_path = os.path.join(UPLOAD_DIR, filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    # Process Image
    img = Image.open(file_path).resize((224, 224))
    img_arr = np.array(img) / 255.0
    img_arr = np.expand_dims(img_arr, axis=0)
    
    # Predict
    preds = skin_model.predict(img_arr)
    class_idx = np.argmax(preds[0])
    class_name = SKIN_CLASSES[class_idx]
    confidence = float(preds[0][class_idx])
    
    severity = SKIN_SEVERITY_MAP.get(class_name, 0.5)
    risk = "High" if severity > 0.6 else "Low"

    # Generate Grad-CAM Heatmap
    try:
        from utils.grad_cam import GradCAM
        import cv2
        
        # Initialize GradCAM
        # Note: MobileNetV2 last conv layer is usually 'Out_relu' or similar, 
        # but our utility finds it automatically if not specified.
        gram = GradCAM(skin_model, class_idx, layer_name=None) 
        
        # Compute Heatmap
        heatmap = gram.compute_heatmap(img_arr)
        
        # Overlay on original image
        # Resize original image to 224x224 to match model input for overlay
        original_img = np.array(img)
        overlay = gram.overlay_heatmap(heatmap, original_img)
        
        # Save Heatmap Image
        heatmap_filename = f"heatmap_{filename}"
        heatmap_path = os.path.join(UPLOAD_DIR, heatmap_filename)
        cv2.imwrite(heatmap_path, overlay)
        heatmap_url = f"/uploads/{heatmap_filename}"
        
    except Exception as e:
        print(f"Grad-CAM Error: {e}")
        heatmap_url = None

    # Get Recommendation
    rec = get_skin_recommendation(class_name, risk, confidence)
    
    end_time = time.time()
    latency = end_time - start_time

    return SkinPrediction(
        disease_class=class_name,
        confidence=confidence,
        risk_level=risk,
        heatmap_url=heatmap_url,
        recommendation=rec,
        inference_time=latency
    )

@router.post("/predict-risk", response_model=RiskAssessmentOutput)
async def predict_risk(data: RiskAssessmentInput):
    risk_score = fuzzy_sys.compute_risk(
        data.diabetes_prob,
        data.skin_severity_score,
        data.bmi,
        data.age
    )
    
    category = "Low"
    if risk_score > 40: category = "Medium"
    if risk_score > 70: category = "High"

    rec = get_overall_risk_recommendation(category, risk_score)
    
    # Save to History (Default Patient ID 1 for Demo)
    try:
        # Map skin severity back to string for partial compatibility or just use score
        skin_risk_str = "High" if data.skin_severity_score > 0.6 else "Low/Medium"
        save_record(1, data.diabetes_prob, skin_risk_str, risk_score, category)
    except Exception as e:
        print(f"Database Error: {e}")

    return RiskAssessmentOutput(
        risk_score=risk_score,
        risk_category=category,
        recommendation=rec
    )

@router.get("/history/{patient_id}")
async def get_history(patient_id: int):
    try:
        records = get_patient_history(patient_id)
        return {"patient_id": patient_id, "history": records}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
