# ============================================================
# Praktikum 3 Data Mining - Feature Selection
# Filter (Korelasi Pearson, Chi-Square) dan
# Wrapper (Forward Selection, Backward Elimination)
# Template reusable (Program Studi Sains Data, ITERA)
# ============================================================

# ============================================================
# 1. IMPORT LIBRARY DAN KONFIGURASI
# ============================================================

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import chi2, SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- Konfigurasi (SESUAIKAN untuk dataset/kasus lain) ---
# Filter: Korelasi Pearson (data numerik)
PEARSON_TARGET = "BMI"          # kolom target regresi
PEARSON_THRESHOLD = 0.8         # ambang batas |r| (modul: threshold = 0.8)

# Filter: Chi-Square (data kategorik)
CHI2_TARGET = "Churn"           # kolom target
CHI2_ALPHA = 0.05               # fitur signifikan jika p-value < ALPHA

# Wrapper: Forward Selection & Backward Elimination
WRAPPER_FILE_PATH = "/content/heart - heart.csv"   # sesuaikan nama dan direktori file
WRAPPER_TARGET = "output"       # kolom target
TEST_SIZE = 0.3                 # pembagian data latih:uji = 70:30
RANDOM_STATE = 42
SFS_N_FEATURES = "auto"         # jumlah fitur terpilih (modul: default SequentialFeatureSelector)
MAX_ITER = 1000                 # parameter Logistic Regression
SOLVER = "liblinear"            # parameter Logistic Regression


# ============================================================
# 2. FILTER METHOD: KORELASI PEARSON
# ============================================================

def pearson_feature_selection(df, target, threshold):
    """Pilih fitur dengan |korelasi Pearson terhadap target| > threshold."""
    corr = df.corr(method="pearson")[target].drop(target)
    selected = corr[abs(corr) > threshold].index.tolist()
    return corr, selected


# Dataset BMI (data numerik)
data_bmi = {
    "Tinggi": [150, 160, 170, 180, 190],
    "Berat": [45, 55, 65, 75, 85],
    "Usia": [10, 25, 30, 18, 20],
    "BMI": [20.0, 21.5, 22.5, 23.1, 23.5]  # Target
}
df_bmi = pd.DataFrame(data_bmi)

# Hitung korelasi Pearson antar fitur dan target, lalu terapkan ambang batas
corr, selected_features = pearson_feature_selection(df_bmi, PEARSON_TARGET, PEARSON_THRESHOLD)
print(f"Nilai Korelasi Fitur terhadap {PEARSON_TARGET}:")
print(corr)
print(f"\nFitur yang Dipilih (|r| > {PEARSON_THRESHOLD}):", selected_features)

# Dataset baru hanya berisi fitur terpilih
X_selected = df_bmi[selected_features]
y = df_bmi[PEARSON_TARGET]
print("\nDataset setelah seleksi fitur:")
print(X_selected)


# ============================================================
# 3. FILTER METHOD: CHI-SQUARE TEST
# ============================================================

# Dataset churn sederhana (data kategorik)
data_churn = {
    "Jenis_Kelamin": ["Pria", "Wanita", "Pria", "Wanita", "Pria",
                      "Wanita", "Pria", "Wanita", "Pria", "Wanita"],
    "Usia": [25, 30, 40, 22, 35, 27, 50, 29, 33, 24],
    "Lama_Berlangganan": [12, 6, 24, 3, 18, 5, 36, 8, 20, 4],
    "Keluhan": ["Tidak", "Ya", "Tidak", "Ya", "Tidak",
                "Ya", "Tidak", "Ya", "Tidak", "Ya"],
    "Pembayaran_Tepat": ["Ya", "Tidak", "Ya", "Tidak", "Ya",
                         "Tidak", "Ya", "Tidak", "Ya", "Tidak"],
    "Churn": ["Tidak", "Ya", "Tidak", "Ya",
              "Tidak", "Ya", "Tidak", "Ya", "Tidak", "Ya"]
}
df_churn = pd.DataFrame(data_churn)
print("\nDataset Awal:")
print(df_churn)

# Encode semua kolom kategorikal menjadi numerik (LabelEncoder)
le = LabelEncoder()
df_encoded = df_churn.apply(le.fit_transform)

# Pisahkan fitur dan target
X = df_encoded.drop(CHI2_TARGET, axis=1)
y = df_encoded[CHI2_TARGET]

# Hitung Chi-Square test dan buat tabel hasil
chi_scores, p_values = chi2(X, y)
chi2_results = pd.DataFrame({
    "Fitur": X.columns,
    "Chi2_Score": chi_scores,
    "p_value": p_values
}).sort_values(by="Chi2_Score", ascending=False)

print("\nHasil Seleksi Fitur (Chi-Square Test):")
print(chi2_results)

# Seleksi fitur signifikan (p-value < alpha)
signif_features = chi2_results[chi2_results["p_value"] < CHI2_ALPHA]
print(f"\n=== Fitur yang Signifikan (p < {CHI2_ALPHA}) ===")
print(signif_features)


# ============================================================
# 4. WRAPPER METHOD: LOAD DATA DAN PEMBAGIAN DATA
# ============================================================

# Import dataset (hipertensi/heart). Sesuaikan nama dan direktori file.
df = pd.read_csv(WRAPPER_FILE_PATH)
print(df.head())

# Tentukan fitur dan target
X = df.drop(columns=[WRAPPER_TARGET])  # semua kolom kecuali target sebagai fitur
y = df[WRAPPER_TARGET]                 # kolom target

# Bagi data latih dan data uji (70:30)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

# Model dasar (Logistic Regression)
model = LogisticRegression(max_iter=MAX_ITER, solver=SOLVER)


# ============================================================
# 5. WRAPPER METHOD: FORWARD SELECTION DAN BACKWARD ELIMINATION
# ============================================================

def sequential_selection(model, X_train, y_train, direction, n_features=SFS_N_FEATURES):
    """Seleksi fitur dengan SequentialFeatureSelector (direction: 'forward'/'backward')."""
    selector = SequentialFeatureSelector(model, n_features_to_select=n_features, direction=direction)
    selector.fit(X_train, y_train)
    return X_train.columns[selector.get_support()]


# Forward Selection (pilih fitur terbaik)
feat_forward = sequential_selection(model, X_train, y_train, "forward")
print("Fitur terpilih (Forward):")
print(list(feat_forward))

# Implementasi Backward Elimination
feat_backward = sequential_selection(model, X_train, y_train, "backward")
print("Fitur terpilih (Backward):", list(feat_backward))


# ============================================================
# 6. EVALUASI KINERJA HASIL SELEKSI FITUR
# ============================================================

def evaluate_features(model, features, X_train, X_test, y_train, y_test):
    """Latih model dengan fitur terpilih dan hitung akurasi pada data uji."""
    model.fit(X_train[features], y_train)
    y_pred = model.predict(X_test[features])
    return accuracy_score(y_test, y_pred)


# Evaluasi performa hasil Forward Selection
acc_f = evaluate_features(model, feat_forward, X_train, X_test, y_train, y_test)
print("Akurasi (Forward):", acc_f)

# Evaluasi performa hasil Backward Elimination
acc_b = evaluate_features(model, feat_backward, X_train, X_test, y_train, y_test)
print("Akurasi (Backward):", acc_b)
