"""Plot the reported validation and final-test AUROC changes."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parent / "results"
test = pd.read_csv(root / "final_test_summary.csv")
validation = pd.read_csv(root / "validation_by_block.csv").groupby("budget")["auroc_change"].mean()
fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
for i, row in enumerate(test.itertuples()):
    ax.errorbar(row.auroc_change, i + .12,
                xerr=[[row.auroc_change - row.change_ci_low],
                      [row.change_ci_high - row.auroc_change]],
                fmt="o", capsize=4, color="#007F78", label="Test (95% CI)" if i == 0 else None)
    ax.scatter(validation[row.budget], i - .12, marker="D", color="#4D5480",
               label="Validation" if i == 0 else None)
ax.axvline(0, color="#777777", linewidth=1, linestyle="--")
ax.set(yticks=[0, 1], yticklabels=["38 labeled participants", "10 labeled participants"],
       xlabel="AUROC change with masked pretraining", ylim=(-.5, 1.5), xlim=(-.03, .075))
ax.set_title("Pretraining effects changed direction on the test split", loc="left")
ax.invert_yaxis()
ax.spines[["right", "top", "left"]].set_visible(False)
ax.legend(frameon=False, loc="lower right")
fig.savefig(root / "auroc_change.png", dpi=180)
