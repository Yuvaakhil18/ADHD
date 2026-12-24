
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

folder = Path("results_clean/site_adjusted_attention")

df = pd.read_csv(folder / "foldwise_attention_effects.csv")

region_names = {
    7: "Frontal_Mid_L",
    28: "Rectus_R",
    29: "Insula_L",
    30: "Insula_R"
}

fig, ax = plt.subplots(figsize=(11, 6))

for roi in [7, 28, 29, 30]:
    subset = df[df["roi_index"] == roi].sort_values("fold")

    name = region_names[roi]

    ax.plot(
        subset["fold"],
        subset["adhd_effect"],
        marker="o",
        linewidth=1.8,
        markersize=7,
        label=name
    )

ax.axhline(
    y=0,
    linestyle="--",
    linewidth=1.5,
    label="No attention difference"
)

ax.set_title(
    "Fold-wise Attention Differences in Four AAL Regions",
    fontsize=14
)
ax.set_xlabel("Cross-validation Fold")
ax.set_ylabel("Adjusted ADHD Effect on CLS Attention")
ax.set_xticks([0, 1, 2, 3, 4])
ax.set_xticklabels(["Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5"])

ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()

output = folder / "foldwise_attention_stability.png"
plt.savefig(output, dpi=300, bbox_inches="tight")
plt.show()

print("Graph saved to:", output)
