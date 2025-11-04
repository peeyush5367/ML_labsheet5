# 18_ridge_regression.py
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split

# Data
X = np.linspace(0, 10, 100).reshape(-1, 1)
y = 2 + X + X**2 + np.random.randn(100, 1)*3

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Ridge Regression
ridge_model = make_pipeline(PolynomialFeatures(degree=5), Ridge(alpha=1.0))
ridge_model.fit(X_train, y_train)

print("Ridge Train R²:", ridge_model.score(X_train, y_train))
print("Ridge Test R²:", ridge_model.score(X_test, y_test))
