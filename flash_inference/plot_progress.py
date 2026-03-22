#!/usr/bin/env python3
"""Plot flash inference experiment progress from results.tsv"""
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results.tsv", sep="\t")
df["tok_per_sec"] = pd.to_numeric(df["tok_per_sec"], errors="coerce")
df["memory_mb"] = pd.to_numeric(df["memory_mb"], errors="coerce")
df["status"] = df["status"].str.strip().str.upper()

print(f"Total experiments: {len(df)}")
counts = df["status"].value_counts()
print(counts.to_string())

fig, ax = plt.subplots(figsize=(14, 7))

valid = df[df["status"] != "CRASH"].copy().reset_index(drop=True)

# Target line
ax.axhline(y=15.0, color="red", linestyle="--", alpha=0.7, linewidth=2, label="Target (15 tok/s)")

# Discarded experiments
disc = valid[valid["status"] == "DISCARD"]
if len(disc):
    ax.scatter(disc.index, disc["tok_per_sec"], c="#cccccc", s=20, alpha=0.5, zorder=2, label="Discarded")

# Kept experiments
kept = valid[valid["status"] == "KEEP"]
if len(kept):
    ax.scatter(kept.index, kept["tok_per_sec"], c="#2ecc71", s=60, zorder=4,
               label="Kept", edgecolors="black", linewidths=0.5)
    # Running best line
    running_best = kept["tok_per_sec"].cummax()
    ax.step(kept.index, running_best, where="post", color="#27ae60",
            linewidth=2, alpha=0.7, zorder=3, label="Running best")
    # Annotate kept experiments
    for idx, row in kept.iterrows():
        desc = str(row["description"]).strip()
        if len(desc) > 40:
            desc = desc[:37] + "..."
        ax.annotate(desc, (idx, row["tok_per_sec"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=7,
                    color="#1a7a3a", alpha=0.85, rotation=25, ha="left", va="bottom")

n_keep = len(kept)
best = kept["tok_per_sec"].max() if len(kept) else 0
ax.set_xlabel("Experiment #", fontsize=12)
ax.set_ylabel("Tokens per Second (higher is better)", fontsize=12)
ax.set_title(f"Flash Inference: Qwen3.5-35B-A3B on M1 Pro | {len(df)} experiments, best={best:.2f} tok/s", fontsize=13)
ax.legend(loc="upper left", fontsize=9)
ax.grid(True, alpha=0.2)
ax.set_ylim(bottom=0)

plt.tight_layout()
plt.savefig("progress.png", dpi=150, bbox_inches="tight")
print(f"Saved progress.png (best={best:.2f} tok/s, target=15.0)")
