import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from pathlib import Path

# 1. Load Data
base = Path(__file__).resolve().parent
df = pd.read_csv(base / "mlr_housing.csv")

# 2. Preprocess
binary_cols = ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"]
for col in binary_cols:
    df[col] = df[col].map({"yes": 1, "no": 0})

df = pd.get_dummies(df, columns=["furnishingstatus"], drop_first=True)

X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Output Results
print(f"Intercept: {model.intercept_}")
print("\nCoefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature} : {coef}")

# 5. Sample Prediction
prediction = model.predict(X_test)
print(f"\nSample predictions:\n{prediction[:5]}")