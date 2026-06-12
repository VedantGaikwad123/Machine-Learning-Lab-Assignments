import numpy as np
import matplotlib.pyplot as plt

# 1. THE DATA
# Each row is [Age, Spending Score]
data = np.array([
    [22, 25], [25, 30], [30, 35],  # Group A (Younger, lower spenders)
    [45, 65], [50, 70], [55, 75]   # Group B (Older, higher spenders)
])

# 2. SETTINGS
k = 2  # We want to find 2 groups (clusters)
# We start by picking the first two points as the "starting centers" (centroids)
centroids = data[:k]

# 3. THE MAIN LOOP (The "Learning" part)
for i in range(10):  # Run the logic 10 times to let the centers move
    clusters = [[] for _ in range(k)] # Create empty lists for our 2 groups
    
    # Step A: Assign every point to the nearest center
    for point in data:
        # Calculate distance to each center
        distances = [np.sqrt(np.sum((point - c)**2)) for c in centroids]
        # Find which center is closest (0 or 1)
        cluster_index = np.argmin(distances)
        clusters[cluster_index].append(point)
    
    # Step B: Move the centers to the middle of their new groups
    new_centroids = []
    for j in range(k):
        # Calculate the average (mean) position of points in this group
        new_centroids.append(np.mean(clusters[j], axis=0))
    
    centroids = np.array(new_centroids)

print("Final Centers (Centroids):")
print(centroids)

# 4. PREDICTING A NEW CUSTOMER
new_customer = np.array([28, 32])
# Find the distance from this new person to our two centers
dist_to_centers = [np.sqrt(np.sum((new_customer - c)**2)) for c in centroids]
assigned_group = np.argmin(dist_to_centers) + 1

print(f"\nA new customer (Age 28, Score 32) belongs to Cluster: {assigned_group}")

# 5. VISUALIZE
for i in range(k):
    points = np.array(clusters[i])
    plt.scatter(points[:, 0], points[:, 1], label=f'Cluster {i+1}')

plt.scatter(centroids[:, 0], centroids[:, 1], marker='X', s=200, color='black', label='Centers')
plt.scatter(new_customer[0], new_customer[1], color='red', marker='*', s=150, label='New Customer')
plt.xlabel('Age')
plt.ylabel('Spending Score')
plt.legend()
plt.title('Our  K-Means Result')
plt.show()