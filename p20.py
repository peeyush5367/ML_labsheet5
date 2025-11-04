# 20_alpha_effect_plot.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

# Data
X = np.linspace(0, 10, 50).reshape(-1, 1)
y = 2 + X + 0.5*X**2 + np.random.randn(50, 1)*3

alphas = np.logspace(-3, 3, 20)
coeffs = []

for alpha in alphas:
    model = make_pipeline(PolynomialFeatures(5), Ridge(alpha=alpha))
    model.fit(X, y)
    ridge = model.named_steps['ridge']
    coeffs.append(ridge.coef_.flatten())

coeffs = np.array(coeffs)

plt.figure(figsize=(8,5))
plt.plot(alphas, coeffs[:, 1:], marker='o')
plt.xscale('log')
plt.xlabel('Alpha (Regularization Strength)')
plt.ylabel('Coefficient Values')
plt.title('Effect of Alpha on Ridge Coefficients')
plt.show()
