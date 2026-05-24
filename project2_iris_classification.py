# =====================================================
# DecodeLabs - Artificial Intelligence
# Project 2: Data Classification Using AI
# Batch: 2026
# =====================================================

print("🚀 DecodeLabs Project 2 - Iris Flower Classification Started\n")

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 3: Load Iris Dataset
iris = load_iris()

print("Dataset Loaded Successfully!")
print(f"Total Flowers: {iris.data.shape[0]}")
print(f"Features: {iris.feature_names}")
print(f"Classes: {iris.target_names}\n")

# Step 4: Convert to DataFrame for easy viewing
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = iris.target
df['species_name'] = df['species'].map({0:'Setosa', 1:'Versicolor', 2:'Virginica'})

print("First 5 Flowers:")
print(df.head())

# Step 5: Separate Features (X) and Target (y)
X = iris.data        # 4 measurements (Sepal, Petal)
y = iris.target      # Flower ka naam (0, 1, 2)

# Step 6: Split Data into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,      # 20% test ke liye
    random_state=42     # same result aaye har baar
)

print(f"Training Flowers: {X_train.shape[0]}")
print(f"Testing Flowers: {X_test.shape[0]}")

# Step 7: Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Data Scaled Successfully!")

# Step 8: Train KNN Model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

print("Model Trained Successfully! ✅")


# Step 9: Make Predictions and Evaluate
y_pred = knn.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {accuracy * 100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))


# Step 10: Test on New Flowers
print("\n" + "="*50)
print("Testing on New Flower Samples:")

new_flowers = np.array([
    [5.1, 3.5, 1.4, 0.2],   # Setosa
    [6.5, 3.0, 5.2, 2.0],   # Virginica
    [5.9, 3.0, 4.2, 1.5]    # Versicolor
])

new_scaled = scaler.transform(new_flowers)
predictions = knn.predict(new_scaled)

for i, pred in enumerate(predictions):
    print(f"New Flower {i+1} → Predicted: {iris.target_names[pred].upper()}")