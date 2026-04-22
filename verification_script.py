import time
import requests
import subprocess
import sys
import os

# Add parent directory to path to import config
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

def verify_system():
    print("Starting System Verification...")
    
    # Start Backend
    print("Launching FastAPI server...")
    server_process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=os.path.abspath(os.path.join(os.path.dirname(__file__))),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    
    # Wait for server to start
    time.sleep(5)
    
    try:
        # Test Root
        print("\nTesting Root Endpoint...")
        resp = requests.get("http://127.0.0.1:8000/")
        assert resp.status_code == 200
        print("Root Endpoint OK (HTML served).")
        
        # Test Diabetes Prediction
        print("\nTesting Diabetes Endpoint...")
        diabetes_payload = {
            "Pregnancies": 1,
            "Glucose": 150,
            "BloodPressure": 72,
            "SkinThickness": 35,
            "Insulin": 0,
            "BMI": 33.6,
            "DiabetesPedigreeFunction": 0.627,
            "Age": 50
        }
        resp = requests.post("http://127.0.0.1:8000/api/predict-diabetes", json=diabetes_payload)
        assert resp.status_code == 200
        data = resp.json()
        print(f"Diabetes Response: {data}")
        assert "is_diabetic" in data
        
        # Test Risk Assessment
        print("\nTesting Risk Assessment Endpoint...")
        risk_payload = {
            "diabetes_prob": 0.8,
            "skin_severity_score": 0.2,
            "bmi": 30,
            "age": 60
        }
        resp = requests.post("http://127.0.0.1:8000/api/predict-risk", json=risk_payload)
        assert resp.status_code == 200
        data = resp.json()
        print(f"Risk Response: {data}")
        assert "risk_score" in data
        
        print("\nSUCCESS: All critical endpoints verified.")
        
    except Exception as e:
        print(f"\nFAILURE: {e}")
        # Print server logs if failed
        out, err = server_process.communicate(timeout=2)
        print("Server Output:", out.decode())
        print("Server Error:", err.decode())
        
    finally:
        server_process.terminate()
        print("Server terminated.")

if __name__ == "__main__":
    verify_system()
