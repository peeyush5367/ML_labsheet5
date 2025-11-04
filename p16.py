# 16_compare_degrees.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# Data
X = np.linspace(0, 10, 100).reshape(-1, 1)
y = 2 + X + X**2 + np.random.randn(100, 1)*3

# Try multiple degrees
for degree in [2, 3, 4]:
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X)
    model = LinearRegression()
    model.fit(X_poly, y)
    y_pred = model.predict(X_poly)
    
    plt.plot(X, y_pred, label=f'Degree {degree}')

plt.scatter(X, y, color='black', label='Data')
plt.legend()
plt.title("Polynomial Regression for Different Degrees")
plt.show()
