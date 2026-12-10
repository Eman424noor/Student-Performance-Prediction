# 1. Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# 2. Load Dataset
data = pd.read_csv("dataset/student_data.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", data.shape)

# 3. Check Missing Values
print("\nMissing Values:")
print(data.isnull().sum())

# 4. Separate Features and Target
X = data.drop("final_marks", axis=1)
y = data["final_marks"]

print("\nInput Features:")
print(X.head())

print("\nTarget Values:")
print(y.head())

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 6. Create Machine Learning Model
model = LinearRegression()

# 7. Train Model
model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# 8. Make Predictions
predictions = model.predict(X_test)

print("\nActual Marks:")
print(y_test.values)

print("\nPredicted Marks:")
print(predictions.round(2))

# 9. Evaluate Model
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nMODEL EVALUATION")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))

# 10. Save Model
joblib.dump(model, "model/student_model.pkl")

print("\nModel Saved Successfully!")