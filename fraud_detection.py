import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Sample transaction dataset
data = {
    "transaction_amount": [100, 2000, 500, 7000, 300, 9000],
    "location_change": [0, 1, 0, 1, 0, 1],
    "account_age_days": [300, 20, 150, 10, 400, 5],
    "fraud": [0, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

# Features and label
X = df[["transaction_amount", "location_change", "account_age_days"]]
y = df["fraud"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

print("Model Accuracy:", accuracy_score(y_test, predictions))
