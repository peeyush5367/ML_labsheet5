# 11_load_and_predict.py
import joblib
import pandas as pd
from sklearn.datasets import load_boston

# Load dataset
boston = load_boston()
X = pd.DataFrame(boston.data, columns=boston.feature_names)

# Load saved model
model = joblib.load("linear_regression_model.pkl")
predictions = model.predict(X.head(5))
print("Predictions on new data:\n", predictions)
