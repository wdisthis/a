# ============================================================
# Praktikum 4 Data Mining - Ukuran Kemiripan dan Jarak
# Cosine Similarity, Korelasi Pearson, Euclidean, Manhattan
# Template reusable (Program Studi Sains Data, ITERA)
# ============================================================

# ============================================================
# 1. IMPORT LIBRARY DAN KONFIGURASI
# ============================================================

import pandas as pd
import numpy as np

# --- Konfigurasi (SESUAIKAN untuk dataset/kasus lain) ---
PAIR_COSINE_PEARSON = ("P1", "P2")   # pasangan objek (pada df): Cosine & Pearson
PAIR_EUCLIDEAN = ("P3", "P4")        # pasangan objek (pada df2): Euclidean
PAIR_MANHATTAN = ("P4", "P5")        # pasangan objek (pada df2): Manhattan
ROUND_DIGITS = 4                     # jumlah desimal untuk pembulatan hasil


# ============================================================
# 2. FUNGSI REUSABLE
# ============================================================

def get_vectors(data, id_a, id_b):
    """Ambil dua objek (baris) dari DataFrame sebagai vektor float."""
    return (data.loc[id_a].values.astype(float),
            data.loc[id_b].values.astype(float))


def cosine_similarity(x, y):
    """Cosine similarity = (x . y) / (||x|| * ||y||). Mengembalikan (dot, ||x||, ||y||, cosine)."""
    dot = np.dot(x, y)
    norm_x = np.linalg.norm(x)
    norm_y = np.linalg.norm(y)
    return dot, norm_x, norm_y, dot / (norm_x * norm_y)


def pearson_correlation(x, y):
    """Korelasi Pearson dari selisih terhadap rata-rata. Mengembalikan (pembilang, penyebut, pearson)."""
    x_c = x - x.mean()
    y_c = y - y.mean()
    total_selisih_rata2 = np.sum(x_c * y_c)
    total_selisih_rata2_kuadrat = np.sqrt(np.sum(x_c ** 2) * np.sum(y_c ** 2))
    return total_selisih_rata2, total_selisih_rata2_kuadrat, total_selisih_rata2 / total_selisih_rata2_kuadrat


def euclidean_distance(a, b):
    """Jarak Euclidean. Mengembalikan (selisih, kuadrat, euclidean)."""
    selisih = a - b
    kuadrat = selisih ** 2
    return selisih, kuadrat, np.sqrt(np.sum(kuadrat))


def manhattan_distance(a, b):
    """Jarak Manhattan (city block). Mengembalikan (selisih absolut, manhattan)."""
    selisih_abs = np.abs(a - b)
    return selisih_abs, np.sum(selisih_abs)


# ============================================================
# 3. DATA AWAL (df) DAN COSINE SIMILARITY
# ============================================================

df = pd.DataFrame({
    "BB": [50, 60, 70, 85, 95],         # Berat badan (kg)
    "TB": [165, 170, 160, 175, 168],    # Tinggi badan (cm)
}, index=["P1", "P2", "P3", "P4", "P5"])
print(df)

# Dua objek yang dibandingkan: P1 dan P2
x, y = get_vectors(df, *PAIR_COSINE_PEARSON)

dot, norm_x, norm_y, cosine = cosine_similarity(x, y)
print("Nilai x . y :", dot)
print("Nilai ||x|| :", round(norm_x, ROUND_DIGITS))
print("Nilai ||y|| :", round(norm_y, ROUND_DIGITS))
print("Nilai Cosine Similarity:", round(cosine, ROUND_DIGITS))


# ============================================================
# 4. KORELASI PEARSON
# ============================================================

# Menggunakan x dan y (P1 dan P2) dari bagian sebelumnya
total_selisih_rata2, total_selisih_rata2_kuadrat, pearson = pearson_correlation(x, y)
print("total_selisih_rata2:", total_selisih_rata2)
print("total_selisih_rata2_kuadrat :", total_selisih_rata2_kuadrat)
print("Pearson :", round(pearson, ROUND_DIGITS))


# ============================================================
# 5. DATA DENGAN 4 FITUR (df2): EUCLIDEAN DAN MANHATTAN
# ============================================================

df2 = pd.DataFrame({
    "BB": [50, 60, 70, 85, 95],
    "TB": [165, 170, 160, 175, 168],
    "Usia": [20, 25, 30, 35, 40],
    "LP": [68, 74, 82, 90, 100],        # Lingkar pinggang
}, index=["P1", "P2", "P3", "P4", "P5"])
print(df2)

# --- 5.1 Jarak Euclidean (P3 dan P4) ---
a, b = get_vectors(df2, *PAIR_EUCLIDEAN)
print(a)
print(b)

selisih, kuadrat, euclidean = euclidean_distance(a, b)
print("Selisih :", selisih)
print("Kuadrat :", kuadrat)
print("Euclidean:", round(euclidean, ROUND_DIGITS))

# --- 5.2 Jarak Manhattan (P4 dan P5) ---
w, t = get_vectors(df2, *PAIR_MANHATTAN)
print(w)
print(t)

selisih_abs, manhattan = manhattan_distance(w, t)
print("Selisih absolut:", selisih_abs)
print("Manhattan:", manhattan)
