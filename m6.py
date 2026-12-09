# ============================================================
# Praktikum 6 Data Mining - Unsupervised Learning: DBSCAN
# Density-Based Spatial Clustering of Applications with Noise
# Template reusable (Program Studi Sains Data, ITERA)
# ============================================================

# ============================================================
# 1. IMPORT LIBRARY DAN KONFIGURASI
# ============================================================

import math
import warnings

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

# Catatan: import khusus Colab pada modul (google.colab.files, IPython.display.Image)
# tidak digunakan pada kode praktikum dan dihilangkan agar file jalan di Python biasa.
warnings.filterwarnings("ignore")

# --- Konfigurasi (SESUAIKAN untuk dataset/kasus lain) ---
RANDOM_SEED = 42
CIRCLES = [(500, 1000), (300, 700), (100, 300)]   # (radius, jumlah titik) tiap lingkaran
CIRCLE_NOISE_LOC, CIRCLE_NOISE_SCALE = -30, 30    # parameter noise normal pada lingkaran
N_NOISE_POINTS = 300                              # jumlah titik noise acak
NOISE_RANGE = (-600, 600)                         # rentang noise acak (randint)
FEATURE_COLS = [0, 1]                             # kolom fitur untuk clustering
CLUSTER_COLORS = ["purple", "red", "blue", "green"]   # warna plot (label -1 = noise = purple)

# DBSCAN parameter (hasil K-distance graph pada modul)
EPS_OPT = 30                # epsilon optimal dari K-distance graph
MIN_SAMPLES_OPT = 6         # minPoints
K_NEIGHBORS = 2             # n_neighbors untuk K-distance graph


# ============================================================
# 2. FUNGSI REUSABLE
# ============================================================

def points_in_circum(r, n=100):
    """Titik-titik acak berbentuk lingkaran radius r dengan noise normal."""
    return [(math.cos(2 * math.pi / n * x) * r + np.random.normal(CIRCLE_NOISE_LOC, CIRCLE_NOISE_SCALE),
             math.sin(2 * math.pi / n * x) * r + np.random.normal(CIRCLE_NOISE_LOC, CIRCLE_NOISE_SCALE))
            for x in range(1, n + 1)]


def plot_clusters(data, label_col, title="DBSCAN Clustering"):
    """Scatter plot hasil clustering berdasarkan kolom label."""
    plt.figure(figsize=(5, 5))
    plt.scatter(data[0], data[1], c=data[label_col],
                cmap=matplotlib.colors.ListedColormap(CLUSTER_COLORS), s=15)
    plt.title(title, fontsize=10)
    plt.xlabel("Feature 1", fontsize=10)
    plt.ylabel("Feature 2", fontsize=10)
    plt.show()


# ============================================================
# 3. IMPORT DATA (TIGA LINGKARAN KONSENTRIS + NOISE)
# ============================================================

np.random.seed(RANDOM_SEED)

# Membuat titik data berbentuk lingkaran
circle_dfs = [pd.DataFrame(points_in_circum(r, n)) for r, n in CIRCLES]

# Menambahkan noise ke dataset
noise_df = pd.DataFrame([(np.random.randint(*NOISE_RANGE), np.random.randint(*NOISE_RANGE))
                         for i in range(N_NOISE_POINTS)])

# Menggabungkan DataFrame
df = pd.concat(circle_dfs + [noise_df], ignore_index=True)
print(df.head())

# Plot dataset dalam feature space
plt.figure(figsize=(5, 5))
plt.scatter(df[0], df[1], s=15, color="grey")
plt.title("Dataset", fontsize=10)
plt.xlabel("Feature 1", fontsize=10)
plt.ylabel("Feature 2", fontsize=10)
plt.show()


# ============================================================
# 4. DBSCAN DEFAULT MODE (eps = 0.5, min_samples = 5)
# ============================================================

dbscan = DBSCAN()  # Di sini epsilon = 0.5 dan min_samples (minPoints) = 5
dbscan.fit(df[FEATURE_COLS])

# DBSCAN plot (semua titik dianggap noise karena eps terlalu kecil)
df["DBSCAN_labels"] = dbscan.labels_
plot_clusters(df, "DBSCAN_labels")


# ============================================================
# 5. MEMILIH PARAMETER: K-DISTANCE GRAPH
# ============================================================

neigh = NearestNeighbors(n_neighbors=K_NEIGHBORS)
nbrs = neigh.fit(df[FEATURE_COLS])
distances, indices = nbrs.kneighbors(df[FEATURE_COLS])

# Plot K-distance graph (epsilon optimal di titik kurva paling tajam)
distances = np.sort(distances, axis=0)
distances = distances[:, 1]
plt.figure(figsize=(8, 4))
plt.plot(distances)
plt.title("K-distance Graph", fontsize=10)
plt.xlabel("Data Points sorted by distance", fontsize=10)
plt.ylabel("Epsilon", fontsize=10)
plt.show()


# ============================================================
# 6. DBSCAN DENGAN PARAMETER BARU
# ============================================================

dbscan_opt = DBSCAN(eps=EPS_OPT, min_samples=MIN_SAMPLES_OPT)
dbscan_opt.fit(df[FEATURE_COLS])

# Label 0,1,2 = klaster, label -1 = noise
df["DBSCAN_opt_labels"] = dbscan_opt.labels_
print(df["DBSCAN_opt_labels"].value_counts())

# Plot hasil klaster
plot_clusters(df, "DBSCAN_opt_labels")


# ============================================================
# 7. BAGIAN YANG MENGGUNAKAN KODE EKSTERNAL (LINK PADA MODUL)
# ============================================================

# 7.1 DBSCAN Algorithm from Scratch: kode tidak tercantum di dalam modul
#     (hanya tautan "link code DBSCAN"), sehingga tidak disertakan di sini.
# 7.2 Studi kasus clustering stasiun cuaca (dataset + kode via tautan "Download link Code"):
#     kode tidak tercantum di dalam modul, sehingga tidak disertakan di sini.
#     Template di atas (DBSCAN + K-distance) dapat dipakai pada data lokasi tersebut
#     dengan mengganti df dan FEATURE_COLS.
