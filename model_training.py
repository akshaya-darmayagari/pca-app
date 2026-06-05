import os
import pandas as pd
import joblib
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Create folders
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# 1. Load and save dataset
diabetes = load_diabetes()
df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
df["Progression"] = diabetes.target  # Saved purely for color mapping in 2D projections
df.to_csv("data/diabetes_pca.csv", index=False)

X = df.drop("Progression", axis=1)

# 2. Scale features (Mandatory for PCA to normalize variance across different metrics)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Fit PCA explaining 90% of the total variance automatically
pca = PCA(n_components=0.90, svd_solver="full", random_state=42)
pca.fit(X_scaled)

print(f"PCA fitting complete. Compressed 10 dimensions down to {pca.n_components_} principal components.")
print(f"Total Preserved Variance: {sum(pca.explained_variance_ratio_) * 100:.2f}%")

# 4. Save artifacts
joblib.dump(pca, "models/pca_model.pkl", compress=3)
joblib.dump(scaler, "models/scaler.pkl", compress=3)

print("PCA model and scaler saved successfully.")