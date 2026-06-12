# DBSCAN (Density-Based Spatial Clustering of Applications with Noise)
# Clusters customer data based on Age and Spending Score using DBSCAN

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# -------------------------------------------
# Step 1: Create Sample Dataset
# -------------------------------------------
# Each row is [Age, Spending Score]
data = np.array([
    [22, 25], [24, 27], [23, 26], [21, 22], [25, 30],   # Dense Group A
    [45, 65], [48, 68], [50, 70], [47, 66], [55, 75],   # Dense Group B
    [60, 90], [62, 88], [58, 85], [63, 92], [61, 89],   # Dense Group C
    [35, 5],  [80, 50], [5, 95]                          # Outliers/Noise
])

# -------------------------------------------
# Step 2: Standardize the Data
# -------------------------------------------
scaler = StandardScaler()
data_scaled = scaler.fit_transform(data)

# -------------------------------------------
# Step 3: Apply DBSCAN
# -------------------------------------------
# eps       : Maximum distance between two points to be considered neighbors
# min_samples: Minimum number of points in a neighborhood to form a core point
dbscan = DBSCAN(eps=0.5, min_samples=3)
labels = dbscan.fit_predict(data_scaled)

# -------------------------------------------
# Step 4: Results
# -------------------------------------------
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise    = list(labels).count(-1)

print("=" * 45)
print("         DBSCAN Clustering Results")
print("=" * 45)
print(f"  Number of clusters found : {n_clusters}")
print(f"  Number of noise points   : {n_noise}")
print(f"  Labels assigned          : {labels}")

# Silhouette score (only valid when more than 1 cluster and no all-noise)
if n_clusters > 1:
    score = silhouette_score(data_scaled, labels)
    print(f"  Silhouette Score         : {score:.4f}")
print("=" * 45)

# -------------------------------------------
# Step 5: Predict Group for a New Customer
# -------------------------------------------
new_customer = np.array([[28, 32]])
new_customer_scaled = scaler.transform(new_customer)

# Find the nearest core point's label
from sklearn.neighbors import NearestNeighbors
core_mask = np.zeros_like(labels, dtype=bool)
core_mask[dbscan.core_sample_indices_] = True
core_points = data_scaled[core_mask]
core_labels = labels[core_mask]

if len(core_points) > 0:
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(core_points)
    dist, idx = nn.kneighbors(new_customer_scaled)
    if dist[0][0] <= dbscan.eps:
        predicted_cluster = core_labels[idx[0][0]]
        print(f"\nNew Customer (Age=28, Score=32) -> Cluster: {predicted_cluster}")
    else:
        print(f"\nNew Customer (Age=28, Score=32) -> Noise Point (no nearby cluster)")
else:
    print("\nNo core points found to assign the new customer.")

# -------------------------------------------
# Step 6: Visualize
# -------------------------------------------
unique_labels = set(labels)
colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))

plt.figure(figsize=(9, 6))

for label, color in zip(sorted(unique_labels), colors):
    if label == -1:
        # Noise points shown as black X markers
        mask = labels == label
        plt.scatter(data[mask, 0], data[mask, 1],
                    c='black', marker='x', s=100, linewidths=2,
                    label='Noise / Outliers', zorder=5)
    else:
        mask = labels == label
        plt.scatter(data[mask, 0], data[mask, 1],
                    color=color, s=80, edgecolors='k', linewidths=0.5,
                    label=f'Cluster {label}')

# Plot the new customer
plt.scatter(new_customer[0, 0], new_customer[0, 1],
            color='red', marker='*', s=250, zorder=6,
            edgecolors='darkred', linewidths=1,
            label='New Customer (28, 32)')

plt.xlabel('Age')
plt.ylabel('Spending Score')
plt.title('DBSCAN Clustering — Customer Segmentation\n'
          f'(eps=0.5, min_samples=3 | Clusters: {n_clusters}, Noise: {n_noise})')
plt.legend(loc='upper left')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
