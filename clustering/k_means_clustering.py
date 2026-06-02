from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# 1. Core K-Means Algorithm Helpers
def init_centroids(X, k, seed=42):
    rng = np.random.default_rng(seed)
    return X[rng.choice(len(X), size=k, replace=False)]

def assign_clusters(X, centroids):
    distances = np.sqrt(((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2))
    return distances.argmin(axis=1)

def update_centroids(X, labels, k):
    new_centroids = []
    for i in range(k):
        pts = X[labels == i]
        if len(pts) == 0:
            new_centroids.append(X[np.random.randint(len(X))])
        else:
            new_centroids.append(pts.mean(axis=0))
    return np.array(new_centroids)

# Main Algorithm
def kmeans(X, k, max_iter=100):
    centroids = init_centroids(X, k)
    for _ in range(max_iter):
        labels = assign_clusters(X, centroids)
        new_centroids = update_centroids(X, labels, k)
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return labels, centroids

# 2. Data Pipeline
def load_and_preprocess(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    df = df[["id", "mean_dist_day", "mean_over_speed_perc"]].copy()
    df["mean_dist_day"] = pd.to_numeric(df["mean_dist_day"], errors="coerce")
    df["mean_over_speed_perc"] = pd.to_numeric(df["mean_over_speed_perc"], errors="coerce")
    df = df.dropna(subset=["mean_dist_day", "mean_over_speed_perc"])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[["mean_dist_day", "mean_over_speed_perc"]])

    return df, X_scaled, scaler

def plot_clusters(df, labels, centroids, scaler, save_path):
    centroids_orig = scaler.inverse_transform(centroids)
    plt.figure(figsize=(8, 5))
    plt.scatter(
        df["mean_dist_day"], df["mean_over_speed_perc"],
        c=labels, cmap="tab10", s=60, edgecolors="black", linewidths=0.3
    )
    plt.scatter(centroids_orig[:, 0], centroids_orig[:, 1], marker="X", s=200, c="black")
    plt.xlabel("Mean Distance per Day")
    plt.ylabel("Overspeed Percentage")
    plt.title("K-means Driver Clusters")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.show()

# 3. Execution Main
def main():
    base = Path(__file__).resolve().parent
    inp = base / "driver-data.csv"
    out = base / "driver-data-clustered.csv"
    plot_path = base / "driver-clusters.png"

    k = 3

    # Pipeline execution
    df, X_scaled, scaler = load_and_preprocess(inp)
    labels, centroids = kmeans(X_scaled, k)

    # Save outputs
    df["cluster"] = labels
    df.to_csv(out, index=False)
    plot_clusters(df, labels, centroids, scaler, plot_path)

    print(f"k: {k}")
    print(f"Saved: {out}")
    print(f"Plot: {plot_path}")

if __name__ == "__main__":
    main()