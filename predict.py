# ==========================================
# Heart Disease Classifier (V2)
# Prediction Program
# ==========================================

# ------------------------------------------
# Step 1: Import required libraries
# ------------------------------------------
import pandas as pd
import joblib

# ------------------------------------------
# Step 2: Load the trained machine learning model
# ------------------------------------------
print("Loading trained model...")

model = joblib.load("heart_model.pkl")

print("Model loaded successfully!\n")

# ------------------------------------------
# Step 3: Take input from the user
# ------------------------------------------
age = int(input("Enter Age: "))
bp = int(input("Enter Blood Pressure: "))
chol = int(input("Enter Cholesterol: "))
hr = int(input("Enter Heart Rate: "))

# ------------------------------------------
# Step 4: Store user input in a DataFrame
# The column names must match the training data.
# ------------------------------------------
patient_data = pd.DataFrame({
    "Age": [age],
    "BP": [bp],
    "Cholesterol": [chol],
    "HeartRate": [hr]
})

# ------------------------------------------
# Step 5: Predict heart disease risk
# ------------------------------------------
prediction = model.predict(patient_data)

# ------------------------------------------
# Step 6: Display the prediction result
# ------------------------------------------
print("\n========== Prediction Result ==========")

if prediction[0] == 1:
    print("Heart Disease Risk : HIGH")
    print("\nRecommendation:")
    print("- Consult a cardiologist.")
    print("- Maintain a healthy diet.")
    print("- Exercise regularly.")
    print("- Monitor blood pressure and cholesterol.")
else:
    print("Heart Disease Risk : LOW")
    print("\nRecommendation:")
    print("- Continue a healthy lifestyle.")
    print("- Exercise regularly.")
    print("- Eat a balanced diet.")
    print("- Schedule routine health checkups.")

print("\n=======================================")
print("Prediction completed successfully!")