import pandas as pd
from sklearn.cluster import KMeans

# Load dataset

df = pd.read_csv("Mall_Customers.csv")

# Show first 5 rows

print(df.head())
import matplotlib.pyplot as plt

# Scatter plot


# Select features

X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

print(X.head())
# Create KMeans model

kmeans = KMeans(n_clusters=5, random_state=42)

# Train model

kmeans.fit(X)

# Create cluster labels

df["Cluster"] = kmeans.labels_

print(df.head())
# Visualize clusters

# Visualize customer clusters

plt.figure(figsize=(10, 7))

# Scatter plot with colors

scatter = plt.scatter(
df["Annual Income (k$)"],
df["Spending Score (1-100)"],
c=df["Cluster"],
s=100
)

# Title and labels

plt.title("Customer Segmentation", fontsize=16)
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")

# Cluster labels

plt.text(120, 90, "High Income\nHigh Spending", fontsize=10)
plt.text(15, 85, "Low Income\nHigh Spending", fontsize=10)
plt.text(20, 10, "Low Income\nLow Spending", fontsize=10)
plt.text(105, 10, "High Income\nLow Spending", fontsize=10)
plt.text(45, 50, "Average Customers", fontsize=10)

# Save graph

plt.savefig("customer_segments.png")

# Show graph

plt.show()
