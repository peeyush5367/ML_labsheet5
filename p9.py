# 09_statsmodels_regression.py
import pandas as pd
import statsmodels.api as sm
from sklearn.datasets import load_boston

# Load data
boston = load_boston()
X = pd.DataFrame(boston.data, columns=boston.feature_names)
y = boston.target

# Add constant term for intercept
X = sm.add_constant(X)

# Fit regression model
model = sm.OLS(y, X).fit()
print(model.summary())
