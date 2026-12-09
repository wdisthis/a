# ============================================================
# Praktikum 1 Data Mining - Data Understanding & Data Preprocessing
# Template reusable (Program Studi Sains Data, ITERA)
# Dataset contoh: diabetes.csv
# ============================================================

# ============================================================
# 1. IMPORT LIBRARY DAN KONFIGURASI
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Catatan: "%matplotlib inline" (magic command notebook) tidak diperlukan
# di file .py; grafik ditampilkan lewat plt.show().

# --- Konfigurasi (SESUAIKAN untuk dataset/kasus lain) ---
FILE_PATH = "diabetes.csv"      # nama/path file CSV
TARGET_COLUMN = "Outcome"       # kolom target/label (untuk cek data imbalance)
N_ROWS = 5                      # jumlah baris untuk head/tail/sample
COLUMN_EXAMPLE = "BMI"          # contoh satu kolom (seleksi kolom, boxplot, duplikat)
STAT_COLUMN = "Pregnancies"     # contoh kolom untuk describe() per atribut
COUNT_COLUMN = "Insulin"        # contoh kolom untuk value_counts() per atribut
FILTER_COLUMN = "Age"           # kolom untuk filter data
FILTER_THRESHOLD = 35           # filter: FILTER_COLUMN > FILTER_THRESHOLD
ROW_START, ROW_END = 1, 3       # baris ke-m sampai ke-n (iloc[m:n+1])


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(FILE_PATH)  # membuka file csv


# ============================================================
# 3. DATA UNDERSTANDING: MELIHAT DAN MEMILIH DATA
# ============================================================

print("=== 5 baris pertama ===")
print(df.head(N_ROWS))

print("\n=== 5 baris terbawah ===")
print(df.tail(N_ROWS))

print(f"\n=== {N_ROWS} baris random ===")
print(df.sample(N_ROWS))

print("\n=== Jumlah baris dan kolom ===")
print(df.shape)

print(f"\n=== Memilih satu kolom: {COLUMN_EXAMPLE} ===")
print(df[COLUMN_EXAMPLE])

print(f"\n=== Memilih baris ke-{ROW_START} sampai ke-{ROW_END} (iloc) ===")
print(df.iloc[ROW_START:ROW_END + 1])  # batas akhir iloc tidak termasuk, maka +1

print(f"\n=== Filter data: {FILTER_COLUMN} > {FILTER_THRESHOLD} ===")
filtered = df[df[FILTER_COLUMN] > FILTER_THRESHOLD]
print(filtered)


# ============================================================
# 4. DATA UNDERSTANDING: INFORMASI DAN STATISTIK DESKRIPTIF
# ============================================================

print("\n=== Informasi dasar dataset ===")
df.info()

print("\n=== Jenis data tiap kolom ===")
print(df.dtypes)

print("\n=== Statistik deskriptif data numerik ===")
print(df.describe())

print(f"\n=== Statistik deskriptif atribut {STAT_COLUMN} ===")
print(df[STAT_COLUMN].describe())

print("\n=== Komposisi semua data ===")
print(df.value_counts())

print(f"\n=== Komposisi atribut {COUNT_COLUMN} ===")
print(df[COUNT_COLUMN].value_counts())


# ============================================================
# 5. VERIFIKASI KUALITAS DATA
# ============================================================

# --- 5.1 Identifikasi missing values ---
print("\n=== Jumlah nilai hilang di setiap kolom ===")
print(df.isnull().sum())

# --- 5.2 Identifikasi duplikat data ---
print(f"\n=== Duplikat pada atribut {COLUMN_EXAMPLE} (groupby count) ===")
print(df.groupby(COLUMN_EXAMPLE)[COLUMN_EXAMPLE].agg("count"))

duplikat = df[df.duplicated(keep=False)]  # identifikasi baris duplikat
print("Baris Duplikat:")
print(duplikat)

# --- 5.3 Identifikasi outlier ---
correlation_matrix = df.corr()  # menghitung korelasi antar kolom
sns.heatmap(correlation_matrix)  # matriks korelasi sebagai heatmap
print(correlation_matrix)        # menampilkan nilai korelasi
plt.show()                       # menampilkan plot

sns.boxplot(x=COLUMN_EXAMPLE, data=df)  # data sebagai boxplot
plt.show()

# --- 5.4 Identifikasi data tidak berimbang (imbalanced) ---
print(f"\n=== Variabel unik pada atribut {TARGET_COLUMN} ===")
print(df[TARGET_COLUMN].unique())

print(f"\n=== Komposisi atribut {TARGET_COLUMN} ===")
print(df[TARGET_COLUMN].value_counts())
