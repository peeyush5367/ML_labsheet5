# 14_polynomial_regression.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# Sample data
X = np.linspace(0, 10, 50).reshape(-1, 1)
y = 2 + 0.5 * X + 1.5 * X**2 + np.random.randn(50, 1) * 3

# Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_pred_lin = lin_reg.predict(X)

# Polynomial Regression
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)
poly_reg = LinearRegression()
poly_reg.fit(X_poly, y)
y_pred_poly = poly_reg.predict(X_poly)

# Plot comparison
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, y_pred_lin, color='red', label='Linear Regression')
plt.plot(X, y_pred_poly, color='green', label='Polynomial Regression (Degree 2)')
plt.legend()
plt.title("Linear vs Polynomial Regression")
plt.show()
