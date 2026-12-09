# ============================================================
# Praktikum Data Mining - Deteksi Komunitas dengan NetworkX
# dan Algoritma Girvan-Newman
# Template reusable (Program Studi Sains Data, ITERA)
# ============================================================

# ============================================================
# 1. IMPORT LIBRARY DAN KONFIGURASI
# ============================================================

import matplotlib.pyplot as plt
import networkx as nx
from networkx.algorithms.community.centrality import girvan_newman
from networkx.algorithms.community import modularity

# --- Konfigurasi (SESUAIKAN untuk graf/kasus lain) ---
def load_graph():
    """Ganti dengan graf Anda sendiri (mis. nx.read_edgelist("graf.txt"))."""
    return nx.karate_club_graph()

# Visualisasi contoh 1 (dua komunitas pertama)
TWO_GROUP_COLORS = ("blue", "green")
# Visualisasi komunitas terbaik (modularity)
COMMUNITY_COLORS = ["red", "blue", "green", "orange", "purple", "cyan"]
FIG_SIZE = (8, 6)
NODE_SIZE = 500
PLOT_TITLE = "Deteksi Komunitas dengan Girvan–Newman"


# ============================================================
# 2. GIRVAN-NEWMAN: PEMBAGIAN PERTAMA (DUA KOMUNITAS)
# ============================================================

G = load_graph()

# girvan_newman mengembalikan iterator partisi pada tiap level iterasi
communities = girvan_newman(G)

node_groups = []
for com in next(communities):
    node_groups.append(list(com))
print(node_groups)

# Warnai node berdasarkan kelompok pertama (biru) dan sisanya (hijau)
color_map = []
for node in G:
    if node in node_groups[0]:
        color_map.append(TWO_GROUP_COLORS[0])
    else:
        color_map.append(TWO_GROUP_COLORS[1])

nx.draw(G, node_color=color_map, with_labels=True)
plt.show()


# ============================================================
# 3. GIRVAN-NEWMAN: SEMUA LEVEL + PEMILIHAN KOMUNITAS TERBAIK (MODULARITY)
# ============================================================

def best_partition_by_modularity(G):
    """Jalankan Girvan-Newman pada semua level; kembalikan (partisi terbaik, semua partisi, semua modularity)."""
    all_partitions, all_modularity = [], []
    for communities in girvan_newman(G):               # ambil semua level komunitas
        communities = [list(c) for c in communities]
        all_partitions.append(communities)
        Q = modularity(G, communities)
        all_modularity.append(Q)
        print(f"Level {len(all_partitions)}: {len(communities)} komunitas, modularity={Q:.4f}")
    best_index = all_modularity.index(max(all_modularity))
    return all_partitions[best_index], all_partitions, all_modularity


def plot_communities(G, communities, colors=COMMUNITY_COLORS, title=PLOT_TITLE):
    """Visualisasi graf dengan warna berbeda untuk tiap komunitas."""
    color_map = {}
    for i, comm in enumerate(communities):
        for node in comm:
            color_map[node] = colors[i % len(colors)]
    node_colors = [color_map[n] for n in G.nodes()]

    plt.figure(figsize=FIG_SIZE)
    nx.draw(G, node_color=node_colors, with_labels=True, node_size=NODE_SIZE)
    plt.title(title)
    plt.show()


G = load_graph()   # memuat graph
best_communities, all_partitions, all_modularity = best_partition_by_modularity(G)

print("\n Komunitas terbaik berdasarkan modularity:")
print(best_communities)

# Visualisasi komunitas terbaik
plot_communities(G, best_communities)
