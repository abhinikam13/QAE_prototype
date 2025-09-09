# File: src/preprocessing.py

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# -------------------------------
# Load dataset (Windows-safe path)
# -------------------------------
df = pd.read_csv(r"your dataset path")

# -------------------------------
# Select only numeric columns for features
# -------------------------------
numeric_cols = df.select_dtypes(include=['float64','int64']).columns
numeric_cols = numeric_cols.drop('Class', errors='ignore')  # exclude label if exists
X = df[numeric_cols]

# -------------------------------
# Standardize features
# -------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------------
# PCA for dimensionality reduction (3 features for QAE)
# -------------------------------
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)

# -------------------------------
# Save preprocessed data
# -------------------------------
df_pca = pd.DataFrame(X_pca, columns=['PC1','PC2','PC3'])
if 'Class' in df.columns:
    df_pca['Class'] = df['Class']

df_pca.to_csv(r"data/preprocessed_data.csv", index=False)
print("Preprocessing complete! Saved to data/preprocessed_data.csv")
