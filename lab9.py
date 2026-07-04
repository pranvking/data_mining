import numpy as np
from sklearn.linear_model import LinearRegression

X = np.array([[1], [2], [3], [4], [5]])
y = np.array([20000, 25000, 35000, 45000, 55000])

model = LinearRegression()

model.fit(X, y)

print("Coefficient:", model.coef_[0])
print("Intercept:", model.intercept_)

prediction = model.predict([[6]])

print("Predicted Salary for 6 Years Experience:", prediction[0])

