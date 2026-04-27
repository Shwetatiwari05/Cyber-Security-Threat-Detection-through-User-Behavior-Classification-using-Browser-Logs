# train_model.py
# =====================================================================
# User Activity Log Risk Intelligence System (UALRIS)
# =====================================================================

import pandas as pd
import numpy as np
import pickle
import os
import sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

print("=" * 60)
print("   UALRIS — ML Model Training & Behavior Classification")
print("=" * 60)

# ── Load Data ─────────────────────────────────────────────────────────
if not os.path.exists("processed_history.csv"):
    print("❌ processed_history.csv not found. Run preprocess.py first.")
    sys.exit(1)

df = pd.read_csv("processed_history.csv")
print(f"✅ Loaded {len(df)} rows.")

# ── Features ──────────────────────────────────────────────────────────
feature_cols = ["hour_of_day", "time_gap", "visit_frequency", "is_search_activity"]
feature_cols = [c for c in feature_cols if c in df.columns]

print(f"   Using features: {feature_cols}")

df = df.dropna(subset=feature_cols).reset_index(drop=True)

# ── 🔥 Add Noise (reduce overfitting) ─────────────────────────────────
df["visit_frequency"] += np.random.normal(0, 1, len(df))
df["time_gap"] += np.random.normal(0, 0.5, len(df))

# ── Label Logic ───────────────────────────────────────────────────────
freq_75  = df["visit_frequency"].quantile(0.75)
freq_med = df["visit_frequency"].median()

def label_row(row):
    score = 0

    if row["visit_frequency"] > freq_75:
        score += 1
    if row.get("is_search_activity", 0) == 1 and row["visit_frequency"] > freq_med:
        score += 1

    # 🔥 randomness
    if np.random.rand() < 0.1:
        score += 1

    return 1 if score >= 1 else 0

df["label"] = df.apply(label_row, axis=1)

print("\nLabel distribution:")
print(df["label"].value_counts())

# ── Train/Test Split ──────────────────────────────────────────────────
X = df[feature_cols].values
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── Models ────────────────────────────────────────────────────────────
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
}

best_model = None
best_acc = 0
best_name = ""

print("\n── Model Comparison ─────────────────────────")
for name, model in models.items():
    model.fit(X_train_s, y_train)
    acc = accuracy_score(y_test, model.predict(X_test_s))
    print(f"{name:25s} → {acc:.4f}")

    if acc > best_acc:
        best_acc = acc
        best_model = model
        best_name = name

print(f"\n🏆 Best model: {best_name} (accuracy={best_acc:.4f})")

# ── Report ────────────────────────────────────────────────────────────
y_pred = best_model.predict(X_test_s)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ── Predictions ───────────────────────────────────────────────────────
if hasattr(best_model, "predict_proba"):
    proba = best_model.predict_proba(scaler.transform(X))[:, 1]
else:
    proba = best_model.predict(scaler.transform(X)).astype(float)

df["risk_score"] = (proba * 100).round(1)
df["prediction"] = best_model.predict(scaler.transform(X))
df["label_text"] = df["prediction"].map({0: "Normal", 1: "Suspicious"})

# ── Save CSV ──────────────────────────────────────────────────────────
df.to_csv("processed_history.csv", index=False)
print("\n✅ Updated processed_history.csv with predictions")

# ── Save Model ────────────────────────────────────────────────────────
bundle = {
    "model": best_model,
    "scaler": scaler,
    "feature_cols": feature_cols,
    "model_name": best_name,
    "accuracy": best_acc,
}

with open("model.pkl", "wb") as f:
    pickle.dump(bundle, f)

print("✅ Saved model.pkl")
print("\n🚀 Done! Run → streamlit run app.py")