# 17_overfitting_check.py
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split

# Data
X = np.linspace(0, 10, 100).reshape(-1, 1)
y = 2 + X + 0.5*X**2 + np.random.randn(100, 1)*3

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

for degree in [1, 2, 3, 5, 8]:
    poly = PolynomialFeatures(degree=degree)
    X_poly_train = poly.fit_transform(X_train)
    X_poly_test = poly.transform(X_test)

    model = LinearRegression()
    model.fit(X_poly_train, y_train)

    print(f"Degree {degree} => Train R²: {model.score(X_poly_train, y_train):.3f}, Test R²: {model.score(X_poly_test, y_test):.3f}")
