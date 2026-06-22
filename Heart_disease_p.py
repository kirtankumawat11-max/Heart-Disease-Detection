# Heart Disease Prediction Project

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv("heart_disease_data.csv")

# Display Dataset Information
print("First 5 Rows:")
print(df.head())

print("\nLast 5 Rows:")
print(df.tail())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nTarget Value Counts:")
print(df['target'].value_counts())

# 1 = Heart Disease
# 0 = Healthy Heart

# Separate Features and Target
X = df.drop(columns=['target'])
Y = df['target']

# Split Dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    stratify=Y,
    random_state=23
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, Y_train)

# Make Predictions
Y_pred = model.predict(X_test)

# Calculate Accuracy
score = accuracy_score(Y_test, Y_pred)

print("\nModel Accuracy:", round(score * 100, 2), "%")

# -------------------------------
# Heart Disease Prediction System
# -------------------------------

print("\nHeart Disease Prediction")

input_data = (
    62, 0, 0, 140, 268, 0, 0,
    160, 0, 3.6, 0, 2, 2
)

# Convert Input Data to NumPy Array
input_array = np.asarray(input_data)

# Reshape for Single Prediction
input_array = input_array.reshape(1, -1)

# Prediction
prediction = model.predict(input_array)

if prediction[0] == 0:
    print("Result: Healthy Heart")
else:
    print("Result: Heart Disease Detected")