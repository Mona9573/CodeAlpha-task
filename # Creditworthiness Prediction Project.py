# Creditworthiness Prediction Project
# Author: Soumith Reddy
# Models: Logistic Regression, Decision Tree, Random Forest

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# ---------------------------
# 1. Synthetic Dataset Creation
# ---------------------------
np.random.seed(42)
n_samples = 1000

data = {
    "income": np.random.randint(20000, 150000, n_samples),
    "debt": np.random.randint(1000, 50000, n_samples),
    "late_payments": np.random.randint(0, 10, n_samples),
    "loan_amount": np.random.randint(1000, 50000, n_samples),
    "credit_utilization": np.random.uniform(0.1, 1.0, n_samples),
    "employment_years": np.random.randint(0, 40, n_samples),
    "age": np.random.randint(18, 70, n_samples),
}

# Target: 1 = creditworthy, 0 = not creditworthy
data["creditworthy"] = (
    (data["income"] > 40000).astype(int)
    & (data["debt"] < 20000).astype(int)
    & (data["late_payments"] < 5).astype(int)
    & (data["credit_utilization"] < 0.6).astype(int)
).astype(int)

df = pd.DataFrame(data)

print("Dataset Sample:\n", df.head())

# ---------------------------
# 2. Feature Selection & Train-Test Split
# ---------------------------
X = df.drop("creditworthy", axis=1)
y = df["creditworthy"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale numerical features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------------------
# 3. Models
# ---------------------------
models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None

    results.append([name, accuracy, precision, recall, f1, roc_auc])

    print(f"\n===== {name} =====")
    print(classification_report(y_test, y_pred, zero_division=0))

# ---------------------------
# 4. Results Summary
# ---------------------------
results_df = pd.DataFrame(
    results, columns=["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
)
print("\nModel Performance Comparison:\n", results_df)