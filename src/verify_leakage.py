import pandas as pd

X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

print("Shapes:", X_train.shape, X_test.shape, y_train.shape, y_test.shape)
print("Class column in X?", "Class" in X_train.columns or "Class" in X_test.columns)
print("Fraud % train:", round(y_train.mean() * 100, 4))
print("Fraud % test :", round(y_test.mean() * 100, 4))
print("Train Amount median:", round(X_train["Amount"].median(), 4))
print("Test Amount median :", round(X_test["Amount"].median(), 4))

overlap = pd.merge(X_train, X_test, how="inner")
print("Rows common in train and test:", len(overlap))