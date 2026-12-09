# ============================================================
# Praktikum 11 Data Mining - Association Rule Mining
# Apriori dari nol, mlxtend, dan studi kasus Toko Kelontong
# Template reusable (Program Studi Sains Data, ITERA)
# ============================================================

# ============================================================
# 1. IMPORT LIBRARY DAN KONFIGURASI
# ============================================================

import time
from itertools import combinations

import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

# --- Konfigurasi (SESUAIKAN untuk dataset/kasus lain) ---
DATA = "data/p11_transaksi_toko.csv"   # file transaksi (format panjang: no_invoice, tanggal, item, qty)
COL_INVOICE, COL_ITEM, COL_QTY = "no_invoice", "item", "qty"
RETUR_PREFIX = "R"                     # invoice retur diawali huruf ini

# Bagian B (data Han): min support count & min confidence
HAN_MIN_COUNT = 2
HAN_MIN_CONF = 0.70

# Bagian D (studi kasus)
CASE_MIN_SUPPORT = 0.03
CASE_MIN_CONF = 0.5
CASE_ALGORITHM = "fpgrowth"            # "apriori" atau "fpgrowth"
FILTER_MIN_LIFT = 1.2
FILTER_MAX_ANTECEDENT = 1
FILTER_DROP_ITEMS = ("Air Mineral",)   # item sangat populer yang dibuang dari aturan
TOP_N_ITEMS = 5

# Bagian E (eksperimen minsup)
MINSUP_LIST = [0.10, 0.05, 0.03, 0.02, 0.01]
FIG_MINSUP = "p11_eksperimen_minsup.png"
FIG_RULES = "p11_rules_scatter.png"


# ============================================================
# 2. BAGIAN A: SUPPORT, CONFIDENCE, LIFT (DATA TAN)
# ============================================================

def support_count(itemset, transaksi):
    """Banyaknya transaksi yang memuat itemset (σ)."""
    itemset = set(itemset)
    return sum(1 for t in transaksi if itemset <= set(t))


def support(itemset, transaksi):
    """Proporsi transaksi yang memuat itemset."""
    return support_count(itemset, transaksi) / len(transaksi)


def confidence(X, Y, transaksi):
    """conf(X ⇒ Y) = σ(X ∪ Y) / σ(X)."""
    return support_count(set(X) | set(Y), transaksi) / support_count(X, transaksi)


def lift(X, Y, transaksi):
    """lift(X ⇒ Y) = conf(X ⇒ Y) / s(Y). >1 positif, =1 independen, <1 negatif."""
    return confidence(X, Y, transaksi) / support(Y, transaksi)


# Data Tan, Steinbach, Karpatne & Kumar (2019)
data_tan = [
    {"Roti", "Susu"},
    {"Roti", "Popok", "Bir", "Telur"},
    {"Susu", "Popok", "Bir", "Cola"},
    {"Roti", "Susu", "Popok", "Bir"},
    {"Roti", "Susu", "Popok", "Cola"},
]
X, Y = {"Popok"}, {"Bir"}   # contoh aturan {Popok} => {Bir}; ganti sesuai kebutuhan
print("=== Bagian A: data Tan ===")
print("support_count :", support_count(X | Y, data_tan))
print("support       :", support(X | Y, data_tan))
print("confidence    :", confidence(X, Y, data_tan))
print("lift          :", lift(X, Y, data_tan))


# ============================================================
# 3. BAGIAN B: APRIORI DARI NOL (DATA HAN)
# ============================================================

def apriori_gen(L_prev, k):
    """Bangkitkan kandidat k-itemset: JOIN (k-2 item pertama sama) + PRUNE (semua (k-1)-subset frequent)."""
    prev = sorted(tuple(sorted(x)) for x in L_prev)        # itemset terurut: ('I1','I2')
    prev_set = set(frozenset(x) for x in prev)
    kandidat = set()
    for i in range(len(prev)):
        for j in range(i + 1, len(prev)):
            p, q = prev[i], prev[j]
            if p[:k - 2] == q[:k - 2]:                      # JOIN
                c = frozenset(p) | frozenset(q)
                # PRUNE: tambahkan c hanya jika len(c) == k dan SEMUA (k-1)-subset ada di prev_set
                if len(c) == k and all(frozenset(s) in prev_set for s in combinations(c, k - 1)):
                    kandidat.add(c)
    return kandidat


def apriori_manual(transaksi, min_count, verbose=True):
    """Apriori level-wise. Mengembalikan {frozenset: σ} untuk semua frequent itemset."""
    item = {i for t in transaksi for i in t}
    L = {frozenset([i]): support_count([i], transaksi) for i in item}
    L = {x: c for x, c in L.items() if c >= min_count}      # L1
    hasil = dict(L)
    k = 2
    while L:
        Ck = apriori_gen(L.keys(), k)
        L = {c: support_count(c, transaksi) for c in Ck}
        L = {c: s for c, s in L.items() if s >= min_count}
        if verbose:
            print("level", k, "| kandidat:", len(Ck), "| frequent:", len(L))
        hasil.update(L)
        k += 1
    return hasil


def generate_rules(frequent, n_transaksi, min_conf):
    """Bangkitkan aturan dari frequent itemset tanpa scan ulang basis data."""
    rules = []
    for L, sL in frequent.items():
        if len(L) < 2:
            continue
        for r in range(1, len(L)):
            for A in combinations(L, r):
                A = frozenset(A)
                B = L - A
                conf = sL / frequent[A]                      # σ(L) / σ(A)
                if conf >= min_conf:
                    rules.append({"antecedent": A, "consequent": B,
                                  "support": sL / n_transaksi, "confidence": conf,
                                  "lift": conf / (frequent[B] / n_transaksi)})   # conf / s(B)
    return rules


# Data Han, Kamber & Pei (2012), Tabel 6.1
data_han = [
    {"I1", "I2", "I5"}, {"I2", "I4"}, {"I2", "I3"},
    {"I1", "I2", "I4"}, {"I1", "I3"}, {"I2", "I3"},
    {"I1", "I3"}, {"I1", "I2", "I3", "I5"}, {"I1", "I2", "I3"},
]
print("\n=== Bagian B: Apriori manual (data Han) ===")
frequent = apriori_manual(data_han, HAN_MIN_COUNT)
print("Jumlah frequent itemset:", len(frequent))
for itemset, s in sorted(frequent.items(), key=lambda kv: (len(kv[0]), sorted(kv[0]))):
    print(sorted(itemset), s)

rules_manual = generate_rules(frequent, len(data_han), HAN_MIN_CONF)
print("\nAturan (minconf = %.0f%%): %d aturan" % (HAN_MIN_CONF * 100, len(rules_manual)))
for r in rules_manual:
    print(sorted(r["antecedent"]), "=>", sorted(r["consequent"]),
          "conf=%.2f lift=%.2f" % (r["confidence"], r["lift"]))


# ============================================================
# 4. BAGIAN C: VALIDASI DENGAN MLXTEND
# ============================================================

def ke_onehot(transaksi):
    """Ubah daftar transaksi menjadi DataFrame boolean (one-hot)."""
    te = TransactionEncoder()
    data = [sorted(t) for t in transaksi]
    return pd.DataFrame(te.fit(data).transform(data), columns=te.columns_)


def mlxtend_rules(onehot, min_support, min_conf, algoritma="apriori"):
    """Frequent itemset (apriori/fpgrowth) + association_rules. min_support dalam proporsi."""
    f = apriori if algoritma == "apriori" else fpgrowth
    fi = f(onehot, min_support=min_support, use_colnames=True)
    return association_rules(fi, num_itemsets=len(onehot),
                             metric="confidence", min_threshold=min_conf)


onehot_han = ke_onehot(data_han)
rules_mlx = mlxtend_rules(onehot_han, HAN_MIN_COUNT / len(data_han), HAN_MIN_CONF)

# Hasil harus identik dengan generate_rules (bandingkan himpunan antecedent, consequent)
set_manual = {(r["antecedent"], r["consequent"]) for r in rules_manual}
set_mlx = set(zip(rules_mlx["antecedents"], rules_mlx["consequents"]))
print("\n=== Bagian C: validasi mlxtend ===")
print("Jumlah aturan mlxtend:", len(rules_mlx))
print("Identik dengan implementasi manual?", set_manual == set_mlx)


# ============================================================
# 5. BAGIAN D: STUDI KASUS "TOKO KELONTONG SEJAHTERA"
# ============================================================

def muat_dan_bersihkan(path=DATA):
    """Muat CSV, rapikan penulisan item, buang retur, dan buang duplikat."""
    df = pd.read_csv(path)
    df[COL_ITEM] = df[COL_ITEM].str.strip().str.title()                                         # rapikan tulisan
    df = df[(df[COL_QTY] > 0) & (~df[COL_INVOICE].str.startswith(RETUR_PREFIX))]                # buang retur
    return df.drop_duplicates().reset_index(drop=True)                                          # buang duplikat


def ke_basket(df):
    """Matriks boolean invoice x item."""
    return pd.crosstab(df[COL_INVOICE], df[COL_ITEM]) > 0


def saring_aturan(rules, min_lift=1.2, max_antecedent=1, buang_item=()):
    """Saring aturan berdasarkan lift, panjang antecedent, dan item yang dibuang."""
    m = (rules["lift"] >= min_lift) & (rules["antecedents"].apply(len) <= max_antecedent)
    for it in buang_item:
        m &= ~rules["antecedents"].apply(lambda s: it in s) & ~rules["consequents"].apply(lambda s: it in s)
    return rules[m].sort_values("lift", ascending=False).reset_index(drop=True)


# --- D.1 Pembersihan & D.2 Basket ---
df_raw = pd.read_csv(DATA)
print("\n=== Bagian D: data mentah ===")
print("Baris:", len(df_raw), "| Invoice:", df_raw[COL_INVOICE].nunique(), "| Item unik:", df_raw[COL_ITEM].nunique())

df_clean = muat_dan_bersihkan(DATA)
print("Setelah pembersihan -> Baris:", len(df_clean), "| Invoice:", df_clean[COL_INVOICE].nunique(),
      "| Item unik:", df_clean[COL_ITEM].nunique())

basket = ke_basket(df_clean)
print("Basket:", basket.shape, "| rata-rata item per keranjang: %.2f" % basket.sum(axis=1).mean(),
      "| min:", basket.sum(axis=1).min(), "| maks:", basket.sum(axis=1).max())

# --- D.3 Eksplorasi: item terpopuler (support tiap item) ---
print("\nItem terpopuler:")
print(basket.mean().sort_values(ascending=False).head(TOP_N_ITEMS))

# --- D.4 Cari aturan ---
rules = mlxtend_rules(basket, min_support=CASE_MIN_SUPPORT, min_conf=CASE_MIN_CONF, algoritma=CASE_ALGORITHM)
print("\nJumlah aturan (minsup %.0f%%, minconf %.0f%%): %d" % (CASE_MIN_SUPPORT * 100, CASE_MIN_CONF * 100, len(rules)))

# Jebakan: confidence tinggi, lift ~ 1 (aturan menuju item paling populer)
print("\nAturan menuju Air Mineral:")
print(rules[rules.consequents == frozenset({"Air Mineral"})][["antecedents", "consequents", "support", "confidence", "lift"]])

# --- D.5 Menyaring aturan yang bermakna ---
rules_filtered = saring_aturan(rules, FILTER_MIN_LIFT, FILTER_MAX_ANTECEDENT, buang_item=FILTER_DROP_ITEMS)
print("\nAturan setelah disaring (%d aturan):" % len(rules_filtered))
print(rules_filtered[["antecedents", "consequents", "support", "confidence", "lift"]])

# --- Visualisasi aturan: support vs confidence, warna = lift ---
plt.figure(figsize=(6, 4))
sc = plt.scatter(rules["support"], rules["confidence"], c=rules["lift"], edgecolor="k", linewidth=0.3)
plt.colorbar(sc, label="lift")
plt.xlabel("support")
plt.ylabel("confidence")
plt.title("%d aturan (minsup %.0f%%, minconf %.0f%%)" % (len(rules), CASE_MIN_SUPPORT * 100, CASE_MIN_CONF * 100))
plt.grid(alpha=0.3)
plt.savefig(FIG_RULES, dpi=150, bbox_inches="tight")
plt.show()


# ============================================================
# 6. BAGIAN E: EKSPERIMEN minsup DAN WAKTU APRIORI vs FP-GROWTH
# ============================================================

hasil_e = []
for ms in MINSUP_LIST:
    t0 = time.perf_counter()
    fa = apriori(basket, min_support=ms, use_colnames=True)
    t1 = time.perf_counter()
    ff = fpgrowth(basket, min_support=ms, use_colnames=True)
    t2 = time.perf_counter()
    hasil_e.append({"minsup": ms, "n_itemset": len(fa),
                    "identik": set(fa["itemsets"]) == set(ff["itemsets"]),
                    "waktu_apriori": t1 - t0, "waktu_fpgrowth": t2 - t1})
df_e = pd.DataFrame(hasil_e)
print("\n=== Bagian E: pengaruh minsup ===")
print(df_e)

# Grafik jumlah itemset vs minsup (disimpan sebagai berkas pengumpulan)
plt.figure(figsize=(6, 4))
plt.plot([m * 100 for m in df_e["minsup"]], df_e["n_itemset"], marker="o")
plt.xlabel("minsup (%)")
plt.ylabel("jumlah frequent itemset")
plt.title("Pengaruh minsup terhadap jumlah itemset")
plt.grid(alpha=0.3)
plt.savefig(FIG_MINSUP, dpi=150, bbox_inches="tight")
plt.show()
