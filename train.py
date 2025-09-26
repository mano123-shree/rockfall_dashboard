# train.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# -----------------------------
# 1. Create Sample Dataset
# -----------------------------
# Columns: rainfall (mm), slope (degrees), vibration (m/s²), label (0=Safe, 1=Warning, 2=Danger)

data = pd.DataFrame({
    "rainfall":   [5, 15, 25, 40, 60, 80, 100, 120, 150, 180],
    "slope":      [10, 20, 30, 45, 55, 65, 75, 80, 85, 90],
    "vibration":  [0.05, 0.1, 0.3, 0.6, 0.8, 1.0, 1.3, 1.5, 1.8, 2.0],
    "label":      [0, 0, 0, 1, 1, 1, 2, 2, 2, 2]  
})

print("📊 Sample dataset created:\n", data)

# -----------------------------
# 2. Split Data
# -----------------------------
X = data[["rainfall", "slope", "vibration"]]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# 3. Train Random Forest
# -----------------------------
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# -----------------------------
# 4. Evaluate Model
# -----------------------------
y_pred = rf_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Model trained successfully! Accuracy: {acc:.2f}")

# -----------------------------
# 5. Save Model
# -----------------------------
joblib.dump(rf_model, "rf_model.pkl")
print("🎉 Model saved as rf_model.pkl")