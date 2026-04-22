import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

class MultiModalFusionSystem:
    def __init__(self):
        # Antecedents
        self.diabetes_prob = ctrl.Antecedent(np.arange(0, 1.1, 0.1), 'diabetes_prob')
        self.skin_severity = ctrl.Antecedent(np.arange(0, 1.1, 0.1), 'skin_severity')
        self.bmi = ctrl.Antecedent(np.arange(0, 60, 1), 'bmi')
        self.age = ctrl.Antecedent(np.arange(0, 100, 1), 'age')
        
        # Consequent
        self.risk = ctrl.Consequent(np.arange(0, 101, 1), 'risk')
        
        # Membership Functions
        
        # Diabetes Probability
        self.diabetes_prob['low'] = fuzz.trimf(self.diabetes_prob.universe, [0, 0, 0.4])
        self.diabetes_prob['medium'] = fuzz.trimf(self.diabetes_prob.universe, [0.3, 0.5, 0.7])
        # High extended to 1.1 to ensure 1.0 is fully captured
        self.diabetes_prob['high'] = fuzz.trimf(self.diabetes_prob.universe, [0.6, 1, 1])
        
        # Skin Severity (Normalized 0-1)
        self.skin_severity['low'] = fuzz.trimf(self.skin_severity.universe, [0, 0, 0.4])
        self.skin_severity['medium'] = fuzz.trimf(self.skin_severity.universe, [0.3, 0.5, 0.7])
        self.skin_severity['high'] = fuzz.trimf(self.skin_severity.universe, [0.6, 1, 1])
        
        # BMI
        self.bmi['underweight'] = fuzz.trimf(self.bmi.universe, [0, 0, 18.5])
        self.bmi['normal'] = fuzz.trimf(self.bmi.universe, [18, 22, 25])
        self.bmi['overweight'] = fuzz.trimf(self.bmi.universe, [24, 27, 30])
        self.bmi['obese'] = fuzz.trapmf(self.bmi.universe, [29, 35, 60, 60])
        
        # Age
        self.age['young'] = fuzz.trimf(self.age.universe, [0, 0, 35])
        self.age['middle'] = fuzz.trimf(self.age.universe, [30, 45, 60])
        self.age['senior'] = fuzz.trapmf(self.age.universe, [55, 70, 100, 100])
        
        # Risk Output
        self.risk['low'] = fuzz.trimf(self.risk.universe, [0, 0, 40])
        self.risk['medium'] = fuzz.trimf(self.risk.universe, [30, 50, 70])
        self.risk['high'] = fuzz.trapmf(self.risk.universe, [60, 80, 100, 100])
        
        # Rules - Multi-Modal Fusion Logic
        rules = [
            # --- High Risk Combinations ---
            # 1. Comorbidity: High Diabetes AND (High Skin Risk OR Obese) -> very high risk
            ctrl.Rule(self.diabetes_prob['high'] & (self.skin_severity['high'] | self.bmi['obese']), self.risk['high']),
            
            # 2. Vulnerable Population: Senior with High Skin Risk or High Diabetes
            ctrl.Rule(self.age['senior'] & (self.skin_severity['high'] | self.diabetes_prob['high']), self.risk['high']),
            
            # --- Medium Risk Combinations ---
            # 3. Warning Signs: Medium Diabetes OR Medium Skin Risk
            ctrl.Rule(self.diabetes_prob['medium'] | self.skin_severity['medium'], self.risk['medium']),
            
            # 4. Metabolic Risk: Obese but currently low diabetes prob (Pre-diabetic state risk)
            ctrl.Rule(self.diabetes_prob['low'] & self.bmi['obese'], self.risk['medium']),
            
            # 5. Age Factor: Senior, even with low acute risks, has baseline medium risk
            ctrl.Rule(self.diabetes_prob['low'] & self.skin_severity['low'] & self.age['senior'], self.risk['medium']),

            # --- Low Risk Combinations ---
            # 6. Healthy Profile: Low Diabetes AND Low Skin AND (Normal BMI OR Young)
            ctrl.Rule(self.diabetes_prob['low'] & self.skin_severity['low'] & (self.bmi['normal'] | self.age['young']), self.risk['low']),
            
            # 7. Isolated Minor Issue: Underweight but otherwise healthy
            ctrl.Rule(self.bmi['underweight'] & self.diabetes_prob['low'] & self.skin_severity['low'], self.risk['low']),
        ]
        
        self.ctrl_sys = ctrl.ControlSystem(rules)
        self.simulation = ctrl.ControlSystemSimulation(self.ctrl_sys)
        
    def compute_risk(self, diabetes_p, skin_sev, bmi_val, age_val):
        self.simulation.input['diabetes_prob'] = diabetes_p
        self.simulation.input['skin_severity'] = skin_sev
        self.simulation.input['bmi'] = bmi_val
        self.simulation.input['age'] = age_val
        
        try:
            self.simulation.compute()
            return self.simulation.output['risk']
        except Exception as e:
            print(f"Error in fuzzy computation: {e}")
            return 50.0  # Default to medium risk on error

if __name__ == "__main__":
    fs = MultiModalFusionSystem()
    print(f"Test Risk (High Diab, Low Skin, Obese, Senior): {fs.compute_risk(0.9, 0.1, 32, 65)}")
