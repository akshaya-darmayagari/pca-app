import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Resolve paths
DIR_PATH = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(DIR_PATH, "data", "diabetes_pca.csv")

# Load data and scale
df = pd.read_csv(file_path)
X = df.drop("Progression", axis=1)

scaler = joblib.load(os.path.join(DIR_PATH, "models", "scaler.pkl"))
pca = joblib.load(os.path.join(DIR_PATH, "models", "pca_model.pkl"))

X_scaled = scaler.transform(X)

# Calculate variance stats
explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print("Explained Variance Ratio per Principal Component:")
for i, ratio in enumerate(explained_variance):
    print(f"  PC{i+1}: {ratio * 100:.2f}% (Cumulative: {cumulative_variance[i] * 100:.2f}%)")

# Plotting Scree & Cumulative Variance Plots
plt.figure(figsize=(12, 5))

# Plot 1: Scree Plot (Individual Variance)
plt.subplot(1, 2, 1)
plt.bar(range(1, len(explained_variance) + 1), explained_variance, color="chocolate", alpha=0.8)
plt.title("Scree Plot")
plt.xlabel("Principal Components")
plt.ylabel("Explained Variance Ratio")
plt.xticks(range(1, len(explained_variance) + 1))

# Plot 2: Cumulative Variance Plot
plt.subplot(1, 2, 2)
plt.plot(range(1, len(explained_variance) + 1), cumulative_variance, marker='o', linestyle='-', color='darkred')
plt.axhline(y=0.90, color='gray', linestyle='--', label="90% Threshold")
plt.title("Cumulative Explained Variance")
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Variance Ratio")
plt.legend()

plt.tight_layout()
plt.show()