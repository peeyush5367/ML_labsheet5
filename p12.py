# 12_predict_function.py
import joblib
import numpy as np

# Load saved model
model = joblib.load("linear_regression_model.pkl")

# Function for prediction
def predict_price(features):
    """features: list or array of feature values"""
    features = np.array(features).reshape(1, -1)
    return model.predict(features)[0]

# Example input (Boston dataset has 13 features)
sample_features = [0.03, 18.0, 2.31, 0.0, 0.54, 6.58, 65.2, 4.09, 1.0, 296.0, 15.3, 396.9, 4.98]
print("Predicted Value:", predict_price(sample_features))
