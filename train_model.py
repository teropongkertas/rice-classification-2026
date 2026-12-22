# ==========================================
# RICE CLASSIFICATION
# Perbandingan KNN dan Random Forest
# ==========================================

import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Membaca dataset
df = pd.read_csv("rice.csv")

print("===================================")
print("RICE CLASSIFICATION")
print("===================================")

print("Ukuran dataset:", df.shape)

# 2. Memisahkan fitur dan target
X = df.drop(columns=["id", "Class"])
y = df["Class"]

print("\nJumlah fitur:", X.shape[1])
print("Jumlah data:", X.shape[0])

# 3. Membagi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nData Training:", X_train.shape)
print("Data Testing:", X_test.shape)

# 4. Membuat model KNN
knn_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", KNeighborsClassifier(n_neighbors=5))
])

# 5. Membuat model Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# 6. Melatih kedua model
models = {
    "KNN": knn_model,
    "Random Forest": rf_model
}

results = []

os.makedirs("models", exist_ok=True)

best_accuracy = 0
best_model = None
best_name = None

for name, model in models.items():

    print("\n===================================")
    print("MODEL:", name)
    print("===================================")

    # Training
    model.fit(X_train, y_train)

    # Prediksi
    y_pred = model.predict(X_test)

    # Evaluasi
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, average="weighted"
    )
    recall = recall_score(
        y_test, y_pred, average="weighted"
    )
    f1 = f1_score(
        y_test, y_pred, average="weighted"
    )

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1-Score :", round(f1, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

    # Memilih model terbaik berdasarkan accuracy
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_name = name

# 7. Menampilkan perbandingan model
results_df = pd.DataFrame(results)

print("\n===================================")
print("PERBANDINGAN MODEL")
print("===================================")

print(results_df.to_string(index=False))

# 8. Menyimpan hasil evaluasi
results_df.to_csv(
    "model_comparison.csv",
    index=False
)

# 9. Menyimpan model terbaik
joblib.dump(best_model, "models/best_model.pkl")

# 10. Menyimpan nama fitur
joblib.dump(
    list(X.columns),
    "models/feature_names.pkl"
)

print("\n===================================")
print("MODEL TERBAIK")
print("===================================")

print("Model:", best_name)
print("Accuracy:", round(best_accuracy, 4))

print("\nModel berhasil disimpan!")
print("Lokasi: models/best_model.pkl")