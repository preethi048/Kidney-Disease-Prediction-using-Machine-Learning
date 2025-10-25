# ================= Train CKD Model =================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
from sklearn.preprocessing import LabelEncoder

# 1. Load dataset
df = pd.read_csv("ckd_dataset.csv")

# 2. Replace missing values & clean
df = df.replace("?", np.nan)
df = df.dropna()

# 3. Encode categorical columns (except target)
le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == "object" and col != "classification":
        df[col] = le.fit_transform(df[col])

# 4. Features & target
X = df.drop(["id", "classification"], axis=1)   # drop id + target column
y = df["classification"]
y = LabelEncoder().fit_transform(y)  # Encode target (ckd=1, notckd=0)

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# 7. Save model
joblib.dump(model, "model.pkl")

print("✅ Model trained & saved as model.pkl")
print("Train Accuracy:", model.score(X_train, y_train))
print("Test Accuracy:", model.score(X_test, y_test))
