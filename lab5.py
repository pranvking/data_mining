import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

data = {
    'Weather': [0,0,1,2,2,1,0,2],
    'Temperature': [1,1,1,0,0,0,1,0],
    'Humidity': [1,1,0,0,1,0,1,0],
    'Play': [0,0,1,1,1,1,0,1]
}

df = pd.DataFrame(data)

X = df[['Weather', 'Temperature', 'Humidity']]
y = df['Play']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = DecisionTreeClassifier(
    criterion='entropy',
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred) * 100)

print("\nDecision Tree:")
print(export_text(model))

