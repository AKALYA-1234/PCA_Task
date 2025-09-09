# trained_model.py

# 1. Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib
import os

# 2. Load dataset
df = pd.read_csv(r"C:\Users\DELL\Downloads\communities_combined.csv",encoding='latin1')

# 3. Select top 10 PCA features (adjust if you used different ones)
top_features = [
    "whitePerCap",
    "PctBSorMore",
    "NumUnderPov",
    "agePct12t29",
    "OwnOccHiQuart",
    "MalePctDivorce",
    "NumIlleg",
    "TotalPctDiv",
    "PersPerRentOccHous",
    "PctOccupManu"
]

# 4. Define X (features) and y (target)
X = df[top_features]
y = df["ViolentCrimesPerPop"]

# 5. Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Build pipeline: scaling + model
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestRegressor(random_state=42, n_jobs=-1))
])

# 7. Train pipeline
pipeline.fit(X_train, y_train)

# 8. Print performance
print("Train R²:", pipeline.score(X_train, y_train))
print("Test R²:", pipeline.score(X_test, y_test))

# 9. Save model
joblib.dump(pipeline, "model.pkl")
print("✅ Model saved as model.pkl")

# 10. Quick check
print("File exists?", os.path.exists("model.pkl"))
