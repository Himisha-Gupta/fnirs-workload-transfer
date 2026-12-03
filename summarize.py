"""Score predictions and bootstrap the paired AUROC change over participants."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def summarize(frame, draws):
    people = np.unique(frame["participant"])
    person_index = {person: i for i, person in enumerate(people)}
    rng = np.random.default_rng(2027)
    counts = rng.multinomial(len(people), np.full(len(people), 1 / len(people)), size=draws)
    detail, summary = [], []
    for budget, rows in frame.groupby("budget"):
        metrics, deltas = [], []
        for block, fold in rows.groupby("blocks"):
            y = fold["label"].to_numpy()
            scratch = fold["scratch_probability"].to_numpy()
            pretrained = fold["pretrained_probability"].to_numpy()
            indices = fold["participant"].map(person_index).to_numpy()
            values = np.array([
                balanced_accuracy_score(y, scratch >= .5),
                balanced_accuracy_score(y, pretrained >= .5),
                roc_auc_score(y, scratch),
                roc_auc_score(y, pretrained),
            ])
            metrics.append(values)
            detail.append(dict(budget=budget, blocks=block, scratch_ba=values[0],
                               pretrained_ba=values[1], scratch_auroc=values[2],
                               pretrained_auroc=values[3], auroc_change=values[3]-values[2]))
            deltas.append([
                roc_auc_score(y, pretrained, sample_weight=draw[indices])
                - roc_auc_score(y, scratch, sample_weight=draw[indices])
                for draw in counts
            ])
        scratch_ba, pretrained_ba, scratch_auc, pretrained_auc = np.mean(metrics, axis=0)
        low, high = np.quantile(np.mean(deltas, axis=0), [.025, .975])
        summary.append(dict(
            budget=budget, scratch_balanced_accuracy=scratch_ba,
            pretrained_balanced_accuracy=pretrained_ba, scratch_auroc=scratch_auc,
            pretrained_auroc=pretrained_auc, auroc_change=pretrained_auc-scratch_auc,
            change_ci_low=low, change_ci_high=high,
        ))
    return pd.DataFrame(detail), pd.DataFrame(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    detail, summary = summarize(pd.read_csv(args.predictions), args.draws)
    for suffix, table in [("by_block", detail), ("summary", summary)]:
        table.to_csv(args.predictions.with_name(f"{args.predictions.stem}_{suffix}.csv"), index=False)
    print(summary.to_string(index=False))
