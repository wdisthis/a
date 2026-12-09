# ============================================================
# Praktikum 5 Data Mining - Supervised Learning
# Decision Tree for Classification (Dataset Iris)
# Template reusable (Program Studi Sains Data, ITERA)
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

# for encoding
from sklearn.preprocessing import LabelEncoder
# for train test splitting
from sklearn.model_selection import train_test_split
# for decision tree object
from sklearn.tree import DecisionTreeClassifier
# for checking testing results
from sklearn.metrics import classification_report, confusion_matrix
# for visualizing tree
from sklearn.tree import plot_tree

# --- Konfigurasi (SESUAIKAN untuk dataset/kasus lain) ---
DATASET_NAME = "iris"            # nama dataset bawaan seaborn (mis. "iris", "penguins")
TARGET_COLUMN = "species"        # kolom target/kelas
CSV_OUTPUT = "Iris.csv"          # nama file penyimpanan dataset
TEST_SIZE = 0.2                  # pembagian data latih:uji = 80:20
RANDOM_STATE = 42                # random_state train_test_split
TREE_PARAMS = {}                 # parameter DecisionTreeClassifier (modul: default)
FIG_PAIRPLOT = "pne.png"         # file simpan pairplot
FIG_CORR = "corr_matrix.png"     # file simpan correlation matrix (modul: "one.png")
FIG_CM = "confusion_matrix.png"  # file simpan confusion matrix (modul: "one.png")
FIG_TREE = "two.png"             # file simpan visualisasi pohon


# ============================================================
# 2. IMPORT DATA
# ============================================================

# Mengetahui semua dataset bawaan yang tersedia di seaborn
print(sns.get_dataset_names())

# Membaca dan menampilkan data
df = sns.load_dataset(DATASET_NAME)
print(df.head())

# Simpan data
df.to_csv(CSV_OUTPUT, index=False)


# ============================================================
# 3. DATA ANALYSIS / PREPROCESSING (EDA)
# ============================================================

# --- 3.1 Informasi dataset ---
print(df.shape)
df.info()
print(df.isnull().any())   # cek nilai hilang per kolom

# --- 3.2 Deskripsi data ---
print(df.describe())

# --- 3.3 Distribusi data (pairplot) ---
sns.pairplot(data=df, hue=TARGET_COLUMN)
plt.savefig(FIG_PAIRPLOT)
plt.show()

# --- 3.4 Correlation matrix (hanya kolom numerik) ---
numeric_df = df.select_dtypes(include=np.number)
plt.figure()
sns.heatmap(numeric_df.corr(), annot=True, cmap="Blues")
plt.title("Correlation Matrix of Iris Dataset (Numeric Features)")
plt.savefig(FIG_CORR)
plt.show()

# --- 3.5 Label encoding: pisahkan target (y) dan fitur (X) ---
target = df[TARGET_COLUMN]
df1 = df.copy()                              # jangan ubah dataset asli
df1 = df1.drop(TARGET_COLUMN, axis=1)
print(df1.shape)

X = df1                                      # atribut/fitur

print(target)                                # variabel target (kategoris)
le = LabelEncoder()
target = le.fit_transform(target)            # mis. setosa:0, versicolor:1, virginica:2
print(target)

y = target                                   # simpan target


# ============================================================
# 4. SPLIT DATA
# ============================================================

# Membagi data latih dan uji (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
print("Training split input- ", X_train.shape)
print("Testing split input- ", X_test.shape)


# ============================================================
# 5. TRAIN MODEL (DECISION TREE)
# ============================================================

dtree = DecisionTreeClassifier(**TREE_PARAMS)
dtree.fit(X_train, y_train)
print("Decision Tree Classifier Created")


# ============================================================
# 6. PREDICT RESULT / SCORE MODEL
# ============================================================

y_pred = dtree.predict(X_test)
print("Classification report - \n", classification_report(y_test, y_pred))


# ============================================================
# 7. EVALUASI MODEL: CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 5))
sns.heatmap(data=cm, linewidths=.5, annot=True, square=True, cmap="Blues")
plt.ylabel("Actual label")
plt.xlabel("Predicted label")
all_sample_title = "Accuracy Score: {0}".format(dtree.score(X_test, y_test))
plt.title(all_sample_title, size=15)
plt.savefig(FIG_CM)
plt.show()


# ============================================================
# 8. VISUALISASI POHON KEPUTUSAN
# ============================================================

# Visualisasi tanpa graphviz.
# Nama kelas diambil dari LabelEncoder (urutan sesuai label 0,1,2).
plt.figure(figsize=(20, 20))
dec_tree = plot_tree(decision_tree=dtree, feature_names=df1.columns,
                     class_names=list(le.classes_), filled=True,
                     precision=4, rounded=True)
plt.savefig(FIG_TREE)
plt.show()
