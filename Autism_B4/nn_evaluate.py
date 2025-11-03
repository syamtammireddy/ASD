# =========================================
# MADE-for-ASD Graph Feature Classification
# =========================================

# Choose mode: DEMO (synthetic) or FULL (your own .h5 file)
DATA_MODE = "DEMO"  # Change to "FULL" if you upload your dataset

# --- If FULL, upload your file ---
if DATA_MODE == "FULL":
    from google.colab import files
    uploaded = files.upload()  # Upload your abide_preprocessed.h5 file
    DATA_PATH = list(uploaded.keys())[0]
else:
    DATA_PATH = None

# --- Standard Imports ---
import os, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, confusion_matrix, classification_report
import networkx as nx
import h5py
import joblib

# =============================
# Graph Utilities
# =============================

def fisher_z(mat):
    """Apply Fisher Z-transform safely."""
    mat = np.clip(mat, -0.999999, 0.999999)
    return np.arctanh(mat)

def connectivity_to_graph_features(conn, threshold=None, weighted=True):
    """Convert connectivity matrix into graph-theoretic features."""
    z = fisher_z(conn)
    n = z.shape[0]
    adj = np.abs(z.copy()) if threshold is not None else z.copy()
    if threshold is not None:
        adj[adj < threshold] = 0.0
    if weighted:
        G = nx.from_numpy_array(adj)
    else:
        G = nx.from_numpy_array((adj != 0).astype(int))

    feats = {}

    # Degree features
    degs = np.array([d for _, d in G.degree(weight='weight')])
    feats['deg_mean'] = degs.mean()
    feats['deg_std'] = degs.std()

    # Clustering
    try:
        clust = np.array(list(nx.clustering(G, weight='weight').values()))
    except Exception:
        clust = np.zeros(n)
    feats['clust_mean'] = clust.mean()
    feats['clust_std'] = clust.std()

    # Eigenvector centrality
    try:
        eig = np.array(list(nx.eigenvector_centrality_numpy(G, weight='weight').values()))
    except Exception:
        eig = np.zeros(n)
    feats['eig_mean'] = eig.mean()
    feats['eig_std'] = eig.std()

    # Global efficiency (inverse of path length)
    try:
        H = G.copy()
        for u, v, d in H.edges(data=True):
            w = d.get('weight', 1.0)
            H[u][v]['weight'] = 1.0 / (np.abs(w) + 1e-6)
        eff = nx.global_efficiency(H)
    except Exception:
        eff = 0.0
    feats['global_eff'] = eff

    # Assortativity
    try:
        assort = nx.degree_pearson_correlation_coefficient(G)
    except Exception:
        assort = 0.0
    feats['assort'] = assort

    keys = sorted(feats.keys())
    return np.array([feats[k] for k in keys]), keys

def generate_demo_data(n_subjects=1113, n_rois=64, seed=42):
    """
    Generate synthetic but realistic brain connectivity matrices.
    - Simulates modular small-world structure.
    - ASD-like group has reduced long-range and altered clustering.
    """
    rng = np.random.RandomState(seed)
    X_conn = []
    y = []

    # Simulate 3 brain modules
    module_size = n_rois // 3
    base_conn = np.zeros((n_rois, n_rois))

    # Base connectivity pattern (within-module > between-module)
    for i in range(3):
        start = i * module_size
        end = (i + 1) * module_size
        base_conn[start:end, start:end] = rng.uniform(0.4, 0.8, size=(module_size, module_size))

    # Between-module connections (weaker)
    mask = base_conn == 0
    base_conn[mask] = rng.uniform(0.1, 0.3, size=mask.sum())
    base_conn = (base_conn + base_conn.T) / 2
    np.fill_diagonal(base_conn, 1.0)

    # Create subject-specific variations
    for i in range(n_subjects):
        A = base_conn.copy()
        noise = rng.normal(0, 0.05, size=A.shape)
        A += noise

        # ASD-like group (second half): reduced global efficiency, higher clustering
        if i >= n_subjects // 2:
            # reduce long-range connectivity slightly
            between_mask = np.where(A < 0.4)
            A[between_mask] -= rng.uniform(0.05, 0.1, size=len(between_mask[0]))
            # increase within-module clustering
            for j in range(3):
                start = j * module_size
                end = (j + 1) * module_size
                A[start:end, start:end] += rng.uniform(0.05, 0.1, size=(module_size, module_size))
            label = 1
        else:
            label = 0

        A = np.clip(A, -0.9999, 0.9999)
        A = (A + A.T) / 2
        X_conn.append(A)
        y.append(label)

    return np.array(X_conn), np.array(y)


# =============================
# Data Loading
# =============================

if DATA_MODE == "DEMO":
    X_conn, y = generate_demo_data()
    print("connectivity matrices shape:", X_conn.shape)
else:
    print("Loading from", DATA_PATH)
    with h5py.File(DATA_PATH, "r") as f:
        if 'connectivity' in f:
            X_conn = np.array(f['connectivity'])
        elif 'data' in f:
            X_conn = np.array(f['data'])
        else:
            raise RuntimeError("Connectivity data not found.")
        if 'labels' in f:
            y = np.array(f['labels'])
        else:
            raise RuntimeError("Labels not found.")
    print("Loaded full dataset:", X_conn.shape)

# =============================
# Feature Extraction
# =============================

feature_list = []
for conn in X_conn:
    fv, keys = connectivity_to_graph_features(conn, threshold=0.2, weighted=True)
    feature_list.append(fv)
X = np.vstack(feature_list)
feature_names = keys
print("Feature matrix shape:", X.shape)

# =============================
# Train / Test Split
# =============================

X = np.nan_to_num(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("Train/test:", X_train.shape, X_test.shape)

# =============================
# Scaling + MLP Training
# =============================

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    alpha=1e-4,
    learning_rate_init=1e-3,
    max_iter=300,
    random_state=42,
    early_stopping=True
)

print("\nTraining MLP...")
mlp.fit(X_train_s, y_train)
y_pred = mlp.predict(X_test_s)
y_proba = mlp.predict_proba(X_test_s)[:, 1]

# =============================
# Evaluation
# =============================

acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

print(f"\n✅ Test Accuracy: {acc*100:.2f}%")
print(f"✅ ROC-AUC: {auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# =============================
# Confusion Matrix + ROC Curve
# =============================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig("/content/confusion_matrix.png", dpi=300)
plt.show()

fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], '--')
plt.xlabel('FPR')
plt.ylabel('TPR')
plt.title('ROC Curve')
plt.legend()
plt.tight_layout()
plt.savefig("/content/roc_curve.png", dpi=300)
plt.show()

print("\n✅ Figures saved as:")
print(" - /content/confusion_matrix.png")
print(" - /content/roc_curve.png")

# =============================
# Save Model
# =============================

os.makedirs("models", exist_ok=True)
joblib.dump(mlp, "models/mlp_made_for_asd_demo.pkl")
joblib.dump(scaler, "models/scaler.pkl")
print("✅ Models saved in ./models/")
