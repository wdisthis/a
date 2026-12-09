# ============================================================
# Praktikum 2 Data Mining
# Data Cleaning, Data Integration, Analisis Korelasi,
# Data Reduction, dan Data Transformation
# Template reusable (Program Studi Sains Data, ITERA)
# ============================================================

# ============================================================
# 1. IMPORT LIBRARY DAN KONFIGURASI
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from statsmodels.graphics.mosaicplot import mosaic
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Catatan: modul ini memakai data contoh yang dibuat langsung di kode.
# Untuk kasus lain, ganti dengan pd.read_csv(FILE_PATH) dan sesuaikan nama kolom.

# --- Konfigurasi (SESUAIKAN untuk dataset/kasus lain) ---
FILE_PATH = None                      # contoh: "data.csv" (None = pakai data contoh modul)
NUMERIC_COLS = ["Umur", "Gaji"]       # kolom numerik yang diimputasi / dicek outlier
CONST_FILL = {"Umur": 30, "Gaji": 4000}   # nilai konstanta untuk imputasi "suka-suka"
OUTLIER_COL = "Umur"                  # kolom untuk deteksi outlier (IQR)
IQR_FACTOR = 1.5                      # pengali IQR
MERGE_KEY = "ID"                      # kunci penggabungan dataset
MERGE_HOW = "inner"                   # jenis merge: inner/left/right/outer
CHI2_ALPHA = 0.05                     # taraf signifikansi uji Chi-Square
RANDOM_SEED = 0                       # seed untuk reproduksibilitas (PCA data)
PCA_COMPONENTS = 2                    # jumlah komponen PCA
HIST_BINS = 20                        # jumlah bin histogram
SAMPLE_FRAC = 0.3                     # proporsi sampling
SAMPLE_RANDOM_STATE = 42              # random_state sampling with/without replacement


# ============================================================
# 2. FUNGSI REUSABLE
# ============================================================

def impute_random_sample(df, cols):
    """Imputasi nilai hilang dengan mengambil sampel acak dari nilai yang ada."""
    result = df.copy()
    for col in cols:
        result[col] = result[col].apply(
            lambda x: np.random.choice(result[col].dropna()) if pd.isnull(x) else x
        )
    return result


def remove_outlier_iqr(df, col, factor=IQR_FACTOR):
    """Hapus baris outlier pada kolom `col` dengan metode IQR."""
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    batas_bawah = Q1 - factor * IQR
    batas_atas = Q3 + factor * IQR
    return df[(df[col] >= batas_bawah) & (df[col] <= batas_atas)]


def decimal_scaling(df):
    """Normalisasi decimal scaling: v' = v / 10^j, j = jumlah digit nilai maksimum."""
    max_value = df.max().max()
    j = len(str(max_value))
    return df / (10 ** j)


# ============================================================
# 3. DATA CLEANING: LOAD DATA DAN MISSING VALUES
# ============================================================

if FILE_PATH:
    df = pd.read_csv(FILE_PATH)
else:
    data = {
        "ID": [1, 2, 3, 4, 5, 6],
        "Nama": ["Andi", "Budi", "Cici", "Dedi", None, "Fina"],
        "Umur": [23, 25, np.nan, 22, 200, np.nan],   # missing + outlier
        "Gaji": [4000, 4200, 4100, None, 4300, 3900]
    }
    df = pd.DataFrame(data)
print("Data Awal:\n", df)

print("\nJumlah nilai hilang di setiap kolom:\n", df.isnull().sum())

# --- 3.1 Menghapus baris yang mengandung data kosong ---
df_dropped = df.dropna()
print("\nData setelah menghapus baris dengan nilai yang hilang:\n", df_dropped)

# --- 3.2 Imputasi: Mean ---
df_mean = df.copy()
for col in NUMERIC_COLS:
    df_mean[col] = df_mean[col].fillna(df_mean[col].mean())
print("\nHasil Imputasi - Mean:\n", df_mean)

# --- 3.3 Imputasi: Median ---
df_median = df.copy()
for col in NUMERIC_COLS:
    df_median[col] = df_median[col].fillna(df_median[col].median())
print("\nHasil Imputasi - Median:\n", df_median)

# --- 3.4 Imputasi: Modus ---
df_mode = df.copy()
for col in NUMERIC_COLS:
    df_mode[col] = df_mode[col].fillna(df_mode[col].mode()[0])
print("\nHasil Imputasi - Modus:\n", df_mode)

# --- 3.5 Imputasi: Konstanta / nilai suka-suka ---
df_const = df.copy()
for col, value in CONST_FILL.items():
    df_const[col] = df_const[col].fillna(value)
print("\nHasil Imputasi - Konstanta:\n", df_const)

# --- 3.6 Imputasi: End of Tail ---
# Umur: mean + 3*std (ekor atas), Gaji: mean - 3*std (ekor bawah)
df_tail = df.copy()
df_tail["Umur"] = df_tail["Umur"].fillna(df_tail["Umur"].mean() + 3 * df_tail["Umur"].std())
df_tail["Gaji"] = df_tail["Gaji"].fillna(df_tail["Gaji"].mean() - 3 * df_tail["Gaji"].std())
print("\nHasil Imputasi - End of Tail:\n", df_tail)

# --- 3.7 Imputasi: Random Sample ---
df_random = impute_random_sample(df, NUMERIC_COLS)
print("\nHasil Imputasi - Random Sample:\n", df_random)


# ============================================================
# 4. DATA CLEANING: OUTLIER
# ============================================================

# Gunakan data hasil imputasi mean
df_clean = df_mean.copy()

# --- 4.1 Deteksi outlier dengan visualisasi (boxplot) ---
plt.figure(figsize=(6, 4))
sns.boxplot(data=df_clean[NUMERIC_COLS])
plt.title("Boxplot untuk Deteksi Outlier")
plt.show()

# --- 4.2 Penanganan outlier dengan metode IQR ---
df_no_outlier = remove_outlier_iqr(df_clean, OUTLIER_COL)
print("\nData tanpa Outlier:\n", df_no_outlier)


# ============================================================
# 5. DATA CLEANING: DATA TIDAK KONSISTEN DAN DUPLIKAT
# ============================================================

# --- 5.1 Penulisan nama kota yang berbeda ---
data_kota = {
    "ID": [1, 2, 3, 4, 5],
    "Kota": ["Jakarta", "jakarta", "JKT", "Bandung", "bdg"]
}
df_kota = pd.DataFrame(data_kota)
df_kota["Kota"] = df_kota["Kota"].str.lower()
mapping_kota = {"jakarta": "Jakarta", "jkt": "Jakarta", "bandung": "Bandung", "bdg": "Bandung"}
df_kota["Kota"] = df_kota["Kota"].replace(mapping_kota)
print("\nData Kota Setelah Normalisasi:\n", df_kota)

# --- 5.2 Format tanggal yang berbeda ---
data_tanggal = {
    "ID": [1, 2, 3],
    "Tanggal": ["2025-01-05", "05/01/2025", "Jan 5, 2025"]
}
df_tgl = pd.DataFrame(data_tanggal)
df_tgl["Tanggal"] = pd.to_datetime(df_tgl["Tanggal"], errors="coerce")
print("\nData Tanggal Setelah Normalisasi:\n", df_tgl)

# --- 5.3 Data duplikat ---
data_duplikat = {
    "ID": [1, 2, 2, 3, 4, 4],
    "Nama": ["Andi", "Budi", "Budi", "Cici", "Dedi", "Dedi"],
    "Umur": [23, 25, 25, 22, 24, 24]
}
df_dup = pd.DataFrame(data_duplikat)
print("\nJumlah Duplikat:", df_dup.duplicated().sum())
df_no_dup = df_dup.drop_duplicates(keep="first")
print("\nData Setelah Hapus Duplikat:\n", df_no_dup)


# ============================================================
# 6. DATA INTEGRATION
# ============================================================

# --- 6.1 Menggabungkan 2 dataset (merge) ---
data_gaji = {
    "ID": [1, 2, 3, 4, 5, 6],
    "Bonus": [500, 600, 550, 650, 700, 580],
    "Departemen": ["IT", "HR", "Finance", "IT", "HR", "Finance"]
}
df_gaji = pd.DataFrame(data_gaji)
df_merge = pd.merge(df_no_outlier, df_gaji, on=MERGE_KEY, how=MERGE_HOW)
print("\nData Hasil Merge:\n", df_merge)

# --- 6.2 Menambahkan baris pada dataset (concatenate) ---
data_cabang = {
    "ID": [7, 8],
    "Nama": ["Gilang", "Hana"],
    "Umur": [28, 27],
    "Gaji": [4500, 4700],
    "Bonus": [600, 650],
    "Departemen": ["IT", "HR"]
}
df_cabang = pd.DataFrame(data_cabang)
df_final = pd.concat([df_merge, df_cabang], ignore_index=True)
print("\nData Setelah Concatenate:\n", df_final)


# ============================================================
# 7. ANALISIS KORELASI
# ============================================================

# --- 7.1 Data numerik: Pearson Correlation dan Covariance ---
data_num = {
    "Umur": [23, 25, 22, 30, 28, 35, 40, 41, 29, 33],
    "Gaji": [4000, 4200, 3900, 5200, 5000, 6000, 7500, 7800, 4900, 5500],
    "Pengeluaran": [2000, 2100, 1800, 3000, 2800, 3500, 4000, 4200, 2700, 3100]
}
df_num = pd.DataFrame(data_num)
print("\nPearson Correlation:\n", df_num.corr(method="pearson"))
print("\nCovariance:\n", df_num.cov())

# --- 7.2 Visualisasi Pearson: Heatmap ---
plt.figure(figsize=(6, 4))
sns.heatmap(df_num.corr(method="pearson"), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Heatmap Korelasi Numerik (Pearson)")
plt.show()

# --- 7.3 Visualisasi Pairplot ---
sns.pairplot(df_num)
plt.suptitle("Pairplot Antar Variabel Numerik", y=1.02)
plt.show()

# --- 7.4 Data nominal: uji Chi-Square ---
data_cat = {
    "Gender": ["Pria", "Wanita", "Pria", "Wanita", "Pria", "Wanita", "Pria", "Wanita", "Pria", "Wanita"],
    "Pembelian": ["Ya", "Tidak", "Ya", "Ya", "Tidak", "Tidak", "Ya", "Ya", "Tidak", "Ya"]
}
df_cat = pd.DataFrame(data_cat)
print("Data Kategorik:\n", df_cat)

# Tabel kontingensi
contingency_table = pd.crosstab(df_cat["Gender"], df_cat["Pembelian"])
print("\nTabel Kontingensi:\n", contingency_table)

# Uji Chi-Square
chi2, p, dof, expected = stats.chi2_contingency(contingency_table)
print("\nChi-Square Test Result:")
print("Chi2 Statistic:", chi2)
print("p-value:", p)
print("Degrees of Freedom:", dof)
print("Expected Frequencies:\n", expected)

# Interpretasi hasil
if p < CHI2_ALPHA:
    print("\nKesimpulan: Ada hubungan signifikan antara Gender dan Pembelian.")
else:
    print("\nKesimpulan: Tidak ada hubungan signifikan antara Gender dan Pembelian.")

# --- 7.5 Visualisasi Mosaic Plot ---
plt.figure(figsize=(6, 4))
mosaic(df_cat, ["Gender", "Pembelian"])
plt.title("Mosaic Plot: Gender vs Pembelian")
plt.show()


# ============================================================
# 8. DATA REDUCTION
# ============================================================

# --- Dataset fitur terstruktur (distribusi normal) untuk PCA, histogram, sampling ---
np.random.seed(RANDOM_SEED)  # reproduksibilitas
data_iris = {
    "Panjang Petal": np.random.normal(loc=3.5, scale=0.5, size=50),
    "Lebar Petal": np.random.normal(loc=1.0, scale=0.3, size=50),
    "Panjang Sepal": np.random.normal(loc=5.0, scale=0.5, size=50),
    "Lebar Sepal": np.random.normal(loc=1.5, scale=0.3, size=50)
}
df_iris = pd.DataFrame(data_iris)
print("\nDataset fitur:\n", df_iris)

# Visualisasi dataset awal
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.scatter(df_iris["Panjang Petal"], df_iris["Lebar Petal"], color="blue", marker="o")
plt.title("Data Awal (Panjang Petal vs Lebar Petal)")
plt.xlabel("Panjang Petal")
plt.ylabel("Lebar Petal")
plt.grid()
plt.tight_layout()
plt.show()

# --- 8.1 Dimensionality Reduction: PCA ---
pca = PCA(n_components=PCA_COMPONENTS)
X_pca = pca.fit_transform(df_iris)
df_pca = pd.DataFrame(data=X_pca, columns=[f"Komponen {i + 1}" for i in range(PCA_COMPONENTS)])
print("\nHasil PCA:\n", df_pca)

plt.figure(figsize=(8, 6))
plt.scatter(df_pca["Komponen 1"], df_pca["Komponen 2"], color="green")
plt.title("Hasil PCA")
plt.xlabel("Komponen 1")
plt.ylabel("Komponen 2")
plt.grid()
plt.tight_layout()
plt.show()

# --- 8.2 Numerosity Reduction: Histogram Analysis ---
for col in df_iris.columns:
    plt.figure(figsize=(6, 4))
    sns.histplot(df_iris[col], kde=True, bins=HIST_BINS, color="skyblue")
    plt.title(f"Distribusi Atribut: {col}")
    plt.xlabel(col)
    plt.ylabel("Frekuensi")
    plt.grid(True)
    plt.show()

# --- 8.3 Numerosity Reduction: Sampling ---
# Simple random sampling
sampled_data = df_iris.sample(frac=SAMPLE_FRAC)
print("\nJumlah data setelah sampling:", len(sampled_data))
print(sampled_data)

# Sampling without replacement
sampled_data_no_replacement = df_iris.sample(frac=SAMPLE_FRAC, random_state=SAMPLE_RANDOM_STATE, replace=False)
print("\nNumber of data points after sampling without replacement:", len(sampled_data_no_replacement))
print(sampled_data_no_replacement)

# Sampling with replacement
sampled_data_with_replacement = df_iris.sample(frac=SAMPLE_FRAC, random_state=SAMPLE_RANDOM_STATE, replace=True)
print("\nNumber of data points after sampling with replacement:", len(sampled_data_with_replacement))
print(sampled_data_with_replacement)


# ============================================================
# 9. DATA TRANSFORMATION (NORMALISASI)
# ============================================================

# Contoh DataFrame untuk Min-Max dan Z-Score
df_ab = pd.DataFrame({"A": [75, 68, 80, 90, 69], "B": [15, 29, 80, 26, 57]})
print("\nDataFrame contoh:\n", df_ab)

# --- 9.1 Min-Max Normalization ---
# Manual: v' = (v - min) / (max - min)
df_normalized = (df_ab - df_ab.min()) / (df_ab.max() - df_ab.min())
print("\nData Normalized (Min-Max):\n", df_normalized)

# Dengan Scikit-learn
scaler = MinMaxScaler()
df_normalized1 = pd.DataFrame(scaler.fit_transform(df_ab), columns=df_ab.columns)
print("\nData Normalized (Min-Max) dengan Scikit-learn:\n", df_normalized1)

# --- 9.2 Z-Score Normalization ---
# Manual: v' = (v - mean) / std
mean = df_ab.mean()
std_dev = df_ab.std()
df_zscore1 = (df_ab - mean) / std_dev
print("\nData Normalized (Z-Score):\n", df_zscore1)

# Dengan Scikit-learn
scaler = StandardScaler()
df_standardized = pd.DataFrame(scaler.fit_transform(df_ab), columns=df_ab.columns)
print("\nData Normalized (Z-Score) dengan Scikit-learn:\n", df_standardized)

# --- 9.3 Normalization by Decimal Scaling ---
df1 = pd.DataFrame({"A": [123, 456, 789, 1011, 1213], "B": [50, 200, 300, 400, 500]})
df1_normalized = decimal_scaling(df1)
print("\nData Normalized (Decimal Scaling):\n", df1_normalized)
