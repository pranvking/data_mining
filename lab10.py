import numpy as np
from sklearn.linear_model import LinearRegression
X = np.array([
    [1000, 2],
    [800, 3],
    [100, 3],
    [1500, 4],
    [5000, 4]
])
y = np.array([250000, 320000, 400000, 450000, 600000])
model = LinearRegression()
model.fit(X, y)
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
prediction = model.predict([[2100, 4]])
print("Predicted House Price:", prediction[0])
