import requests
import json

API_BASE = "http://127.0.0.1:8000"

def test_potability_api():
    print("Testing Water Potability API...")
    
    payload = {
        "ph": 7.5,
        "hardness": 180.0,
        "tds": 20000.0,
        "chloramines": 7.0,
        "sulfate": 300.0,
        "conductivity": 450.0,
        "organic_carbon": 12.0,
        "trihalomethanes": 60.0,
        "turbidity": 3.5,
        "ward": "RS Puram",
        "location": "Test Borewell"
    }
    
    # Note: Case sensitivity check. Pydantic schema uses lowercase. 
    # Backend ManualWaterEntry order: [ph, hardness, tds, chloramines, sulfate, conductivity, organic_carbon, trihalomethanes, turbidity]
    
    formatted_payload = payload

    try:
        response = requests.post(f"{API_BASE}/water/manual", json=formatted_payload)
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print("Response JSON:")
            print(json.dumps(result, indent=2))
            
            if "potability" in result:
                print(f"Potability Prediction: {result['potability']}")
                print(f"Probability: {result['potability_probability']}")
            else:
                print("Potability not found in response")
        else:
            print(f"Error: {response.text}")
    except Exception as e:
        print(f"Connection Error: {e}")

if __name__ == "__main__":
    test_potability_api()
