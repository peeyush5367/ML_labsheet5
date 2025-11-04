# 15_visualize_polynomial_curve.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# Data
X = np.linspace(0, 10, 50).reshape(-1, 1)
y = 1 + 2*X + X**2 + np.random.randn(50, 1)*2

# Polynomial Regression (degree 3)
poly = PolynomialFeatures(degree=3)
X_poly = poly.fit_transform(X)
model = LinearRegression()
model.fit(X_poly, y)
y_pred = model.predict(X_poly)

# Visualization
plt.scatter(X, y, color='blue', label='Data Points')
plt.plot(X, y_pred, color='red', label='Polynomial Curve (Degree 3)')
plt.legend()
plt.title("Polynomial Regression Curve")
plt.show()
