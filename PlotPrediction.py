"""
Plottar modellens prediktion mot den riktiga heatmapen för en video.

Kör: python PlotPrediction.py <videoindex>   (rad i y.npy / pred.npy, default 0)
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ndcg_score

Y = np.load("y.npy")
P = np.load("pred.npy")   # sparas av CNN.py (korsvaliderad prediktion)
i = int(sys.argv[1]) if len(sys.argv) > 1 else 0


def z(v):
    return (v - v.mean()) / (v.std() + 1e-8)


prior = (Y.sum(0) - Y[i]) / (len(Y) - 1)   # medel-heatmap över alla andra videor
x = np.arange(100) + 0.5                   # segmentets mitt, i % av videon

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(x, z(Y[i]), color="#257de0", lw=2, label="Heatmap (facit)")
ax.plot(x, z(P[i]), color="#f47230", lw=2, label="CNN")
ax.plot(x, z(prior), color="#8a8a8a", lw=1.5, ls="--", label="Positionsprior")

top = np.argmax(P[i])
ax.axvspan(top, top + 1, color="#f47230", alpha=0.15, lw=0)   # CNN:ens toppsegment

ndcg_cnn = ndcg_score(Y[i][None], P[i][None], k=10)
ndcg_prior = ndcg_score(Y[i][None], prior[None], k=10)
ax.set_title(f"Video {i}   NDCG@10: CNN {ndcg_cnn:.2f}, prior {ndcg_prior:.2f}", loc="left")
ax.set_xlabel("Position i videon (%)")
ax.set_ylabel("z-poäng inom videon")
ax.set_xlim(0, 100)
ax.grid(axis="y", color="#e5e5e5", lw=0.8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper right")
plt.tight_layout()
plt.show()
