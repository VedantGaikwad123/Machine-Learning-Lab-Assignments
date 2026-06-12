# PCA using California Housing Dataset

import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Load dataset
housing = fetch_california_housing()
x = pd.DataFrame(housing.data, columns=housing.feature_names)
y = pd.DataFrame(housing.target, columns=["MedHouseVal"])

# 1. Standardize the data
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

# 2. Covariance matrix
cov_matrix = np.cov(x_scaled.T)

# 3. Eigen decomposition
eigen_values, eigen_vectors = np.linalg.eig(cov_matrix)

# 4. Sort by eigenvalues
sorted_index = np.argsort(eigen_values)[::-1]
sorted_eigenvectors = eigen_vectors[:, sorted_index]

# Select top 2 principal components
k = 2
eigenvector_subset = sorted_eigenvectors[:, :k]

# 5. Project data
x_reduced = np.dot(x_scaled, eigenvector_subset)
x_reduced = pd.DataFrame(x_reduced, columns=["PC1", "PC2"])

# Output
print("\nReduced Data (first 5 rows):\n", x_reduced.head())

# Visualization
plt.figure(figsize=(8,6))
plt.scatter(x_reduced["PC1"], x_reduced["PC2"], c=y["MedHouseVal"], cmap='viridis', s=10)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Projection - California Housing Dataset")
plt.colorbar(label="Median House Value")
plt.show()