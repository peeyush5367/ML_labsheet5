# 19_lasso_regression.py
import numpy as np
from sklearn.linear_model import Lasso
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split

# Data
X = np.linspace(0, 10, 100).reshape(-1, 1)
y = 3 + X + 0.5*X**2 + np.random.randn(100, 1)*2

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Lasso Regression
lasso_model = make_pipeline(PolynomialFeatures(degree=5), Lasso(alpha=0.1, max_iter=10000))
lasso_model.fit(X_train, y_train)

print("Lasso Train R²:", lasso_model.score(X_train, y_train))
print("Lasso Test R²:", lasso_model.score(X_test, y_test))
