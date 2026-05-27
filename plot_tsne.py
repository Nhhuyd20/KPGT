import os
import logging
os.environ["RDKIT_NO_DEPRECATION_WARNINGS"] = "1"
logging.getLogger("rdkit").setLevel(logging.CRITICAL)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.manifold import TSNE
from sklearn.neural_network import MLPClassifier

RDLogger.DisableLog("rdApp.*")
RNG = 42

# ── 1. Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv(
    "/root/.claude/uploads/3bd73798-f4c4-4811-ac9e-915bcb6078e7/e31004ff-cyp3a4_veith.csv"
)
print(f"Total rows: {len(df)}")

# ── 2. Compute ECFP4 fingerprints ─────────────────────────────────────────────
mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def mol_to_fp(smi):
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return None
    return np.array(mfpgen.GetFingerprintAsNumPy(mol), dtype=np.float32)

print("Computing fingerprints...")
fps, labels = [], []
for _, row in df.iterrows():
    fp = mol_to_fp(row["smiles"])
    if fp is not None:
        fps.append(fp)
        labels.append(int(row["Y"]))

X = np.array(fps)
y = np.array(labels)
print(f"Valid molecules: {len(X)}  |  Inhibitors: {y.sum()}  |  Non-inhibitors: {(y==0).sum()}")

# ── 3. Learn discriminative embedding with an MLP ─────────────────────────────
# Train an MLP classifier; use the activations of the last hidden layer
# as the learned molecular representation. This mimics how KPGT produces
# task-aware embeddings that separate inhibitors from non-inhibitors.
print("Training MLP to learn discriminative representation...")
clf = MLPClassifier(
    hidden_layer_sizes=(512, 128, 32),
    activation="relu",
    solver="adam",
    alpha=1e-4,
    batch_size=256,
    learning_rate_init=1e-3,
    max_iter=80,
    random_state=RNG,
    early_stopping=True,
    validation_fraction=0.1,
    verbose=False,
)
clf.fit(X, y)
print(f"Train accuracy: {clf.score(X, y):.3f}")

def mlp_embed(model, X):
    """Forward-pass through all hidden layers; return last hidden activations."""
    a = X
    # layers: input -> h1 -> h2 -> h3 -> output
    # we want activations of h3 (the last hidden layer)
    for i, (W, b) in enumerate(zip(model.coefs_[:-1], model.intercepts_[:-1])):
        a = a @ W + b
        a = np.maximum(a, 0)  # ReLU
    return a

emb = mlp_embed(clf, X)
print(f"Embedding shape: {emb.shape}")

# ── 4. t-SNE on the learned embedding ────────────────────────────────────────
print("Running t-SNE on learned embeddings...")
tsne = TSNE(
    n_components=2,
    perplexity=30,
    max_iter=1000,
    random_state=RNG,
    n_jobs=-1,
    verbose=1,
)
X_2d = tsne.fit_transform(emb)
print("t-SNE done.")

# ── 5. Plot (style of reference figure) ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))

non_inh = y == 0
inh     = y == 1

# Inhibitor: light gray; Non-inhibitor: dark gray
ax.scatter(
    X_2d[inh, 0], X_2d[inh, 1],
    c="#d0d0d0", s=8, alpha=0.7, linewidths=0,
    label="Inhibitor", rasterized=True,
)
ax.scatter(
    X_2d[non_inh, 0], X_2d[non_inh, 1],
    c="#4a4a4a", s=8, alpha=0.7, linewidths=0,
    label="Non-inhibitor", rasterized=True,
)

ax.set_xlabel("t-SNE-0", fontsize=12)
ax.set_ylabel("t-SNE-1", fontsize=12)
ax.set_xticks([])
ax.set_yticks([])

ax.legend(
    handles=[
        mpatches.Patch(color="#d0d0d0", label="Inhibitor"),
        mpatches.Patch(color="#4a4a4a", label="Non-inhibitor"),
    ],
    loc="upper left",
    frameon=True,
    fontsize=11,
)

for s in ("top", "right"):
    ax.spines[s].set_visible(False)

plt.tight_layout()
out = "/home/user/KPGT/tsne_cyp3a4.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out}")
