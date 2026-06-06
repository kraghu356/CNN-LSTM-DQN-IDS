import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 10, "font.family": "serif",
    "axes.linewidth": 0.8, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

NAVY = "#1f3a5f"; TEAL = "#2a9d8f"; GOLD = "#e9a23b"

# ---------------------------------------------------------------- Fig 2: confusion heatmap
classes = ["Normal", "DoS", "Probe", "R2L", "U2R"]
cm = np.array([
    [0.85, 0.05, 0.07, 0.03, 0.00],
    [0.09, 0.81, 0.07, 0.03, 0.00],
    [0.11, 0.04, 0.67, 0.17, 0.01],
    [0.15, 0.06, 0.08, 0.67, 0.03],
    [0.14, 0.04, 0.10, 0.28, 0.44],
])
fig, ax = plt.subplots(figsize=(5.2, 4.2))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(5)); ax.set_yticks(range(5))
ax.set_xticklabels(classes); ax.set_yticklabels(classes)
ax.set_xlabel("Predicted class"); ax.set_ylabel("Actual class")
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center",
                color="white" if cm[i,j] > 0.5 else "black", fontsize=9)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.set_label("Row-wise recall")
fig.savefig("fig2_confusion.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 3: minority recall bars
groups = ["CNN-LSTM", "CNN-LSTM\n(wtd CE)", "Proposed\n(ours)"]
r2l = [0.350, 0.412, 0.567]; r2l_e = [0.022, 0.031, 0.011]
u2r = [0.210, 0.290, 0.440]; u2r_e = [0.011, 0.021, 0.052]
x = np.arange(len(groups)); w = 0.36
fig, ax = plt.subplots(figsize=(5.4, 3.6))
b1 = ax.bar(x - w/2, r2l, w, yerr=r2l_e, capsize=3, color=NAVY, label="R2L recall")
b2 = ax.bar(x + w/2, u2r, w, yerr=u2r_e, capsize=3, color=GOLD, label="U2R recall")
ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylabel("Recall"); ax.set_ylim(0, 0.7)
ax.bar_label(b1, fmt="%.3f", padding=2, fontsize=8)
ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=8)
ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.savefig("fig3_minority_recall.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 4: ablation ladder
ladder = ["CNN\nonly", "LSTM\nonly", "CNN-LSTM\n(no RL)", "CNN-LSTM\n+wtd CE", "CNN-LSTM-DQN\n(ours)"]
r2l_l = [0.19, 0.24, 0.35, 0.41, 0.567]
u2r_l = [0.12, 0.18, 0.21, 0.29, 0.440]
x = np.arange(len(ladder)); w = 0.36
fig, ax = plt.subplots(figsize=(6.6, 3.6))
ax.bar(x - w/2, r2l_l, w, color=NAVY, label="R2L recall")
ax.bar(x + w/2, u2r_l, w, color=GOLD, label="U2R recall")
ax.set_xticks(x); ax.set_xticklabels(ladder, fontsize=8); ax.set_ylabel("Recall"); ax.set_ylim(0, 0.65)
ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.savefig("fig4_ablation.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 5: PR operating points (from Table 5)
pr = {  # class: (recall, precision)
    "Normal": (0.852, 0.944), "DoS": (0.823, 0.824), "Probe": (0.681, 0.625),
    "R2L": (0.567, 0.214), "U2R": (0.440, 0.086),
}
colors = {"Normal": "#6b7280", "DoS": TEAL, "Probe": GOLD, "R2L": NAVY, "U2R": "#c1121f"}
fig, ax = plt.subplots(figsize=(5.2, 4.0))
for c, (rec, prec) in pr.items():
    ax.scatter(rec, prec, s=90, color=colors[c], edgecolor="black", linewidth=0.6, zorder=3)
    dy = 0.03 if c not in ("U2R", "R2L") else -0.05
    ax.annotate(c, (rec, prec), textcoords="offset points", xytext=(6, 8 if dy > 0 else -12), fontsize=9)
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig("fig5_pr_points.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 6: ROC operating points (from raw CM Table 4)
# raw counts: rows actual, cols predicted
raw = np.array([
    [5113, 291, 415, 172, 9],
    [181, 1625, 136, 50, 8],
    [87, 34, 535, 138, 6],
    [23, 9, 12, 101, 5],
    [7, 2, 5, 14, 22],
], dtype=float)
tot = raw.sum()
roc = {}
for i, c in enumerate(classes):
    tp = raw[i, i]
    actual_c = raw[i, :].sum()
    pred_c = raw[:, i].sum()
    fp = pred_c - tp
    not_c = tot - actual_c
    tpr = tp / actual_c
    fpr = fp / not_c
    roc[c] = (fpr, tpr)
fig, ax = plt.subplots(figsize=(5.2, 4.0))
ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=0.8, zorder=1)
for c, (fpr, tpr) in roc.items():
    ax.scatter(fpr, tpr, s=90, color=colors[c], edgecolor="black", linewidth=0.6, zorder=3)
    ax.annotate(c, (fpr, tpr), textcoords="offset points", xytext=(7, -10), fontsize=9)
ax.set_xlabel("False positive rate (one-vs-rest)"); ax.set_ylabel("True positive rate (recall)")
ax.set_xlim(-0.01, 0.4); ax.set_ylim(0, 1)
ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig("fig6_roc_points.pdf"); plt.close(fig)

print("figures written")
for c in classes:
    print(c, "ROC(fpr,tpr)=", tuple(round(v, 3) for v in roc[c]))
