import numpy as np
from sklearn.linear_model import LinearRegression

X = np.array([
    [1200, 2],
    [1500, 3],
    [1800, 3],
    [2000, 4],
    [2500, 4]
])

y = np.array([250000, 320000, 400000, 450000, 600000])

model = LinearRegression()

model.fit(X, y)

print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)

prediction = model.predict([[2100, 4]])

print("Predicted House Price:", prediction[0])
