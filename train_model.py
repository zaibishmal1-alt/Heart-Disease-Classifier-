# ==========================================
# Heart Disease Classifier (V2)
# Train Machine Learning Model
# Algorithm: Random Forest Classifier
# ==========================================

# Import required libraries
import pandas as pd
import joblib

# Import machine learning modules

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ------------------------------------------
# Step 1: Load the dataset
# ------------------------------------------
print("Loading dataset...")

data = pd.read_csv("heart_data.csv")

# Display first 5 rows
print(data.head())

# ------------------------------------------
# Step 2: Select input features (X)
# ------------------------------------------
X = data[["Age", "BP", "Cholesterol", "HeartRate"]]

# ------------------------------------------
# Step 3: Select output label (Y)
# ------------------------------------------
y = data["Disease"]

# ------------------------------------------
# Step 4: Split dataset into Training and Testing
# ------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ------------------------------------------
# Step 5: Create Random Forest Model
# ------------------------------------------
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# ------------------------------------------
# Step 6: Train the model
# ------------------------------------------
print("\nTraining model...")

model.fit(X_train, y_train)

# ------------------------------------------
# Step 7: Predict on test data
# ------------------------------------------
prediction = model.predict(X_test)

# ------------------------------------------
# Step 8: Calculate accuracy
# ------------------------------------------
accuracy = accuracy_score(y_test, prediction)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# ------------------------------------------
# Step 9: Save the trained model
# ------------------------------------------
joblib.dump(model, "heart_model.pkl")

print("\nModel Saved Successfully as heart_model.pkl")

print("\nProject Completed Successfully!")