def get_diabetes_recommendation(is_diabetic, probability, age, bmi):
    """
    Generate clinical recommendation based on diabetes risk factors.
    """
    if not is_diabetic:
        if probability < 0.3:
            return "Low Risk: Maintain a healthy lifestyle with balanced diet and regular exercise. Routine checkup annually."
        else:
            rec = "Moderate Risk: Monitor blood sugar levels periodically."
            if bmi > 25:
                rec += " Consider weight management strategies."
            return rec
    else:
        rec = "High Risk: Consult a healthcare provider for a comprehensive diabetes screening."
        if probability > 0.8:
            rec += " Immediate medical attention recommended."
        if age > 45:
            rec += " Age is a significant factor; ensure regular cardiovascular screening."
        return rec

def get_skin_recommendation(disease_class, risk_level, confidence):
    """
    Generate recommendation based on skin disease classification.
    """
    if risk_level == "High":
        return f"High Risk Alert: The analysis suggests '{disease_class}' with {confidence*100:.1f}% confidence. This condition requires immediate evaluation by a dermatologist. Do not delay."
    elif risk_level == "Medium":
         return f"Medium Risk: The lesion resembles '{disease_class}'. While likely benign, any changes in shape, color, or size should be checked by a doctor."
    else:
        return f"Low Risk: The lesion appears to be '{disease_class}' (Benign). Monitor for any changes over time."

def get_overall_risk_recommendation(risk_category, risk_score):
    """
    Generate overall health recommendation.
    """
    if risk_category == "High":
        return "Urgent: Unified health score indicates high risk. A multi-specialty medical consultation (Dermatology & Endocrinology) is strongly recommended."
    elif risk_category == "Medium":
        return "Caution: Moderate health risks detected. Schedule a checkup with your general physician to discuss proactive management."
    else:
        return "Optimal: Your overall health risk profile is low. Continue with your current healthy habits."
