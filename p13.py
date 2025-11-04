# 13_polynomial_features.py
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
import pandas as pd

# Example data
X = np.array([[2], [3], [4], [5]])

# Create polynomial features
poly = PolynomialFeatures(degree=3)
X_poly = poly.fit_transform(X)

print(pd.DataFrame(X_poly, columns=poly.get_feature_names_out(['X'])))
