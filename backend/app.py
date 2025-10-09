from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Load model and preprocessing tools
model = joblib.load("model.pkl")
preprocessor = joblib.load("preprocessor.pkl")
label_encoder = joblib.load("label_encoder.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get JSON input
        input_data = request.json
        print("📩 Received:", input_data)

        # 🔧 Rename frontend camelCase keys to match training format
        input_data = {
            'Gender': input_data['gender'],
            'Age': input_data['age'],
            'Occupation': input_data['occupation'],
            'Sleep Duration': input_data['sleepDuration'],
            'Quality of Sleep': input_data['qualityOfSleep'],
            'Physical Activity Level': input_data['activityLevel'],
            'Stress Level': input_data['stressLevel'],
            'BMI Category': input_data['bmiCategory'],
            'Blood Pressure': input_data['bloodPressure'],
            'Heart Rate': input_data['heartRate'],
            'Daily Steps': input_data['dailySteps']
        }

        # Convert to DataFrame
        df = pd.DataFrame([input_data])

        # ✅ Add derived features
        df["Stress_Sleep_Interaction"] = df["Stress Level"] * df["Sleep Duration"]
        df["Activity_Sleep_Ratio"] = df["Physical Activity Level"] / df["Sleep Duration"]

        print("✅ Final input to model:\n", df)

        # Preprocess and predict
        processed_input = preprocessor.transform(df)
        prediction = model.predict(processed_input)
        predicted_label = label_encoder.inverse_transform(prediction)[0]

        return jsonify({"prediction": predicted_label})

    except Exception as e:
        print("❌ Backend Error:", str(e))
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
