# ============================================================
# Praktikum 9 Data Mining - Clustering & Outlier Detection
# K-Means, LOF, Davies-Bouldin, Hierarchical, DBSCAN
# Template reusable (Program Studi Sains Data, ITERA)
# ============================================================

# ============================================================
# 1. IMPORT LIBRARY DAN KONFIGURASI
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import davies_bouldin_score
from scipy.cluster.hierarchy import linkage, dendrogram

# --- Konfigurasi (SESUAIKAN untuk dataset/kasus lain) ---
FILE_PATH = "iris_clusters.csv"
CSV_DELIMITER = ";"
EXCLUDE_COLS = {"id"}                 # kolom yang bukan fitur (huruf kecil)
PLOT_COLS_1 = ("sw", "sl")            # pasangan kolom untuk plot awal (x, y)
PLOT_COLS_2 = ("pl", "pw")            # pasangan kolom kedua (x, y)
K_INITIAL = 3                         # jumlah cluster k-means awal
RANDOM_STATE = 42
LOF_N_NEIGHBORS = 10                  # parameter LOF
N_OUTLIERS = 5                        # jumlah titik paling outlier yang dibuang
K_RANGE = range(2, 11)                # rentang k untuk Davies-Bouldin
LINKAGE_METHODS = ["single", "complete", "average"]
N_CLUSTERS_AGG = 3                    # jumlah cluster hierarchical
FEAT_X, FEAT_Y = 0, 1                 # indeks fitur terskala yang diplot
DENDROGRAM_TRUNCATE_P = 5
DBSCAN_EPS_INITIAL = 1.0              # eps awal (terlalu besar untuk data [0,1])
DBSCAN_MIN_SAMPLES = 5
EPS_CANDIDATES = [0.05, 0.08, 0.10, 0.12, 0.15]
EPS_BEST = 0.15                       # eps terpilih (menghasilkan 2 cluster + noise)


# ============================================================
# 2. LOAD DATASET DAN EKSPLORASI AWAL
# ============================================================

df = pd.read_csv(FILE_PATH, delimiter=CSV_DELIMITER)
print(df.head())

print("Shape (rows, cols):", df.shape)
print("Columns:", list(df.columns))
print("\nData types:")
print(df.dtypes)
print("\nData description:")
print(df.describe())

# Cek missing value dan duplikat
print("\nMissing values per column:")
print(df.isna().sum())
dup_count = df.duplicated().sum()
print("\nDuplicate rows:", dup_count)


# ============================================================
# 3. INITIAL EXPLORATION: K-MEANS (k=3) PADA DATA MENTAH
# ============================================================

# Bangun feature matrix (tanpa kolom id)
feature_cols = [c for c in df.columns if c.lower() not in EXCLUDE_COLS]
data = df[feature_cols].to_numpy()

kmeans = KMeans(n_clusters=K_INITIAL)
kmeans.fit(data)

# Inspeksi assignment dan centroid
labels = kmeans.labels_
centroids = kmeans.cluster_centers_
print("Feature columns used:", feature_cols)
print("Cluster counts:", {i: (labels == i).sum() for i in range(K_INITIAL)})
print("\nCluster centroids (in feature space order above):")
print(centroids)

# Plot sw-sl
plt.figure()
plt.scatter(df[PLOT_COLS_1[0]], df[PLOT_COLS_1[1]], c=kmeans.labels_, cmap="viridis")
plt.xlabel(PLOT_COLS_1[0]); plt.ylabel(PLOT_COLS_1[1])
plt.title(f"k-Means (k={K_INITIAL}): {PLOT_COLS_1[0]} vs {PLOT_COLS_1[1]}")
plt.tight_layout()
plt.show()

# Plot pl-pw
plt.scatter(df[PLOT_COLS_2[0]], df[PLOT_COLS_2[1]], c=kmeans.labels_, cmap="viridis")
plt.xlabel(PLOT_COLS_2[0]); plt.ylabel(PLOT_COLS_2[1])
plt.title(f"k-means (k={K_INITIAL}): {PLOT_COLS_2[0]} vs {PLOT_COLS_2[1]}")
plt.show()


# ============================================================
# 4. OUTLIER DETECTION (LOF) DAN SCALING: PIPELINE A vs B
# ============================================================

X_raw = df[feature_cols].to_numpy()

# --- Pipeline A: Scale -> Detect -> Filter -> k-means ---
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X_raw)

lof = LocalOutlierFactor(n_neighbors=LOF_N_NEIGHBORS)
lof.fit(X_scaled)
scores = lof.negative_outlier_factor_
outliers_A = np.argsort(scores)[:N_OUTLIERS]   # titik paling outlier
print("Pipeline A outlier indices:", outliers_A)

mask_A = np.ones(len(X_scaled), dtype=bool)
mask_A[outliers_A] = False
X_A = X_scaled[mask_A]

kmeans_A = KMeans(n_clusters=K_INITIAL, random_state=RANDOM_STATE)
labels_A = kmeans_A.fit_predict(X_A)
print("Pipeline A cluster counts:", np.bincount(labels_A))
print("Pipeline A centroids:\n", pd.DataFrame(kmeans_A.cluster_centers_, columns=feature_cols))

plt.scatter(X_A[:, 0], X_A[:, 1], c=labels_A, cmap="viridis")
plt.title("Pipeline A (Scale → Outliers → k-means)")
plt.show()

# --- Pipeline B: Detect -> Filter -> Scale -> k-means ---
lof = LocalOutlierFactor(n_neighbors=LOF_N_NEIGHBORS)
lof.fit(X_raw)
scores = lof.negative_outlier_factor_
outliers_B = np.argsort(scores)[:N_OUTLIERS]
print("Pipeline B outlier indices:", outliers_B)

mask_B = np.ones(len(X_raw), dtype=bool)
mask_B[outliers_B] = False
X_raw_clean = X_raw[mask_B]

scaler = MinMaxScaler()
X_B = scaler.fit_transform(X_raw_clean)

kmeans_B = KMeans(n_clusters=K_INITIAL, random_state=RANDOM_STATE)
labels_B = kmeans_B.fit_predict(X_B)
print("Pipeline B cluster counts:", np.bincount(labels_B))
print("Pipeline B centroids:\n", pd.DataFrame(kmeans_B.cluster_centers_, columns=feature_cols))

plt.scatter(X_B[:, 0], X_B[:, 1], c=labels_B, cmap="viridis")
plt.title("Pipeline B (Outliers → Scale → k-means)")
plt.show()


# ============================================================
# 5. CLUSTER VALIDITY: MEMILIH k DENGAN DAVIES-BOULDIN INDEX
# ============================================================

X_task3 = X_A   # scaled + outliers removed (Pipeline A)

scores = []
k_values = K_RANGE
for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE)
    labels = kmeans.fit_predict(X_task3)
    score = davies_bouldin_score(X_task3, labels)
    scores.append(score)
    print(f"k={k}, DB index={score:.4f}")

# k terbaik (DB index terendah)
best_k = k_values[int(np.argmin(scores))]
print("\nBest k by Davies–Bouldin index:", best_k)

# Plot kurva DB
plt.plot(k_values, scores, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Davies–Bouldin index (lower = better)")
plt.title("Task 3: Choosing k with Davies–Bouldin index")
plt.show()

# Visualisasi clustering untuk k terbaik
best_model = KMeans(n_clusters=best_k, random_state=RANDOM_STATE)
best_labels = best_model.fit_predict(X_task3)

plt.scatter(X_task3[:, 0], X_task3[:, 1], c=best_labels, cmap="viridis")
plt.title(f"Clustering visualization with best k={best_k}")
plt.xlabel(feature_cols[0]); plt.ylabel(feature_cols[1])
plt.show()


# ============================================================
# 6. HIERARCHICAL (AGGLOMERATIVE) CLUSTERING DAN DENDROGRAM
# ============================================================

def show_dendrogram(X, method="single", truncate_p=DENDROGRAM_TRUNCATE_P):
    """Tampilkan dendrogram (linkage `method`) dengan truncate level."""
    Z = linkage(X, method=method)
    plt.figure(figsize=(10, 5))
    dendrogram(Z, truncate_mode="level", p=truncate_p)
    plt.title(f"Dendrogram ({method} linkage)")
    plt.xlabel("Sample index"); plt.ylabel("Distance")
    plt.show()


# Gunakan data cleaned + scaled dari Pipeline A
X_comp = X_A
feat_x, feat_y = FEAT_X, FEAT_Y
methods = LINKAGE_METHODS
n_clusters = N_CLUSTERS_AGG

results = {}

plt.figure(figsize=(14, 4))
for i, m in enumerate(methods, 1):
    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage=m)
    labels = agg.fit_predict(X_comp)
    unique, counts = np.unique(labels, return_counts=True)
    results[m] = dict(zip(unique, counts))

    # scatter untuk perbandingan visual
    ax = plt.subplot(1, len(methods), i)
    sc = ax.scatter(X_comp[:, feat_x], X_comp[:, feat_y], c=labels, s=28, cmap="viridis")
    ax.set_title(f"{m.capitalize()} link — n={n_clusters}\nsizes: {results[m]}")
    ax.set_xlabel(f"feature[{feat_x}]"); ax.set_ylabel(f"feature[{feat_y}]")

plt.tight_layout()
plt.show()

print(f"Cluster sizes (n_clusters={n_clusters}):")
for m in methods:
    print(f"  {m:8s} -> {results[m]}")

# Dendrogram untuk tiap metode linkage
for m in methods:
    show_dendrogram(X_comp, method=m)


# ============================================================
# 7. DBSCAN (DENSITY-BASED CLUSTERING)
# ============================================================

def count_clusters_noise(labels):
    """Hitung jumlah cluster (tanpa noise) dan jumlah titik noise."""
    n_noise = np.sum(labels == -1)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    return n_clusters, n_noise


# --- 7.1 DBSCAN dengan eps awal (data hasil Pipeline A, ternormalisasi [0,1]) ---
data = X_A

db = DBSCAN(eps=DBSCAN_EPS_INITIAL, min_samples=DBSCAN_MIN_SAMPLES)
labels_db = db.fit_predict(data)
n_clusters, n_noise = count_clusters_noise(labels_db)
print(f"DBSCAN with eps={DBSCAN_EPS_INITIAL}, min_samples={DBSCAN_MIN_SAMPLES}")
print("Clusters (excluding noise):", n_clusters)
print("Noise points:", n_noise)

# --- 7.2 Plot k-distance ---
def k_distances2(X, n):
    neighbors = NearestNeighbors(n_neighbors=n)
    neighbors_fit = neighbors.fit(X)
    distances, indices = neighbors_fit.kneighbors(X)
    return distances, indices


k = DBSCAN_MIN_SAMPLES   # min_samples
distances, indices = k_distances2(data, k)
# urutkan jarak ke tetangga ke-k tiap titik
kth = np.sort(distances[:, -1])   # gunakan tetangga ke-k, bukan [:,1]
plt.plot(kth)
plt.xlabel("Sorted points")
plt.ylabel(f"Distance to {k}-th neighbor")
plt.title(f"k-distance plot (min_samples = {k})")
plt.show()

# --- 7.3 Coba beberapa nilai eps ---
for eps in EPS_CANDIDATES:
    model = DBSCAN(eps=eps, min_samples=DBSCAN_MIN_SAMPLES)
    labs = model.fit_predict(data)
    n_clusters, n_noise = count_clusters_noise(labs)
    print(f"eps={eps:.3f} -> clusters={n_clusters}, noise={n_noise}")

# --- 7.4 DBSCAN dengan eps terbaik ---
best = DBSCAN(eps=EPS_BEST, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(data)

plt.scatter(data[:, 0], data[:, 1], c=best, cmap="viridis", s=28)
plt.title(f"DBSCAN (eps={EPS_BEST}, min_samples={DBSCAN_MIN_SAMPLES}) — two clusters + noise")
plt.xlabel(feature_cols[0]); plt.ylabel(feature_cols[1])
plt.show()
