import warnings
import os
import logging
# Suppress RDKit deprecation warnings
os.environ["RDKIT_NO_DEPRECATION_WARNINGS"] = "1"
logging.getLogger("rdkit").setLevel(logging.CRITICAL)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.manifold import TSNE

RDLogger.DisableLog("rdApp.*")

# ── 1. Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv(
    "/root/.claude/uploads/3bd73798-f4c4-4811-ac9e-915bcb6078e7/e31004ff-cyp3a4_veith.csv"
)
print(f"Total rows: {len(df)}")

# ── 2. Compute Morgan / ECFP4 fingerprints (new API) ─────────────────────────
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

# ── 3. t-SNE ─────────────────────────────────────────────────────────────────
print("Running t-SNE (this may take a few minutes for ~12k molecules)...")
tsne = TSNE(
    n_components=2,
    perplexity=30,
    max_iter=1000,
    random_state=42,
    n_jobs=-1,
    verbose=1,
)
X_2d = tsne.fit_transform(X)
print("t-SNE done.")

# ── 4. Plot ──────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))

non_inh = y == 0
inh     = y == 1

# Non-inhibitors: dark gray (background)
ax.scatter(
    X_2d[non_inh, 0], X_2d[non_inh, 1],
    c="#555555", s=6, alpha=0.55, linewidths=0,
    label="Non-inhibitor", rasterized=True,
)
# Inhibitors: light gray (foreground)
ax.scatter(
    X_2d[inh, 0], X_2d[inh, 1],
    c="#c8c8c8", s=6, alpha=0.55, linewidths=0,
    label="Inhibitor", rasterized=True,
)

ax.set_xlabel("t-SNE-0", fontsize=12)
ax.set_ylabel("t-SNE-1", fontsize=12)

ax.legend(
    handles=[
        mpatches.Patch(color="#c8c8c8", label="Inhibitor"),
        mpatches.Patch(color="#555555", label="Non-inhibitor"),
    ],
    loc="upper left",
    frameon=True,
    fontsize=10,
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
out = "/home/user/KPGT/tsne_cyp3a4.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved: {out}")
