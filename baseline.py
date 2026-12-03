"""Build a participant split, prepare Tufts windows, and score validation baselines."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CHANNELS = [
    f"{site}_{kind}_{chromophore}"
    for site in ("AB", "CD")
    for chromophore in ("O", "DO")
    for kind in ("I", "PHI")
]


def prepare(root, output, seed):
    files = sorted(root.rglob("*.csv"))
    ids = [path.stem for path in files]
    if len(ids) < 10 or len(set(ids)) != len(ids):
        raise ValueError("Expected at least 10 uniquely named participant CSVs.")
    shuffled = np.random.default_rng(seed).permutation(ids)
    holdout = round(len(ids) * 0.2)
    split = {
        participant: ("test" if i < holdout else "validation" if i < 2 * holdout else "train")
        for i, participant in enumerate(shuffled)
    }

    signals, participants, labels, positions = [], [], [], []
    rejected = 0
    for path in files:
        frame = pd.read_csv(path, usecols=["chunk", "label", *CHANNELS])
        groups = frame.groupby("chunk", sort=True)
        if frame["chunk"].isna().any() or not groups.ngroups:
            raise ValueError(f"Missing chunk IDs or empty data in {path}")
        retained = 0
        for i, (_, window) in enumerate(groups):
            condition = window["label"].unique()
            values = window[CHANNELS].to_numpy(dtype=np.float32)
            if len(values) != 150 or len(condition) != 1 or condition[0] not in range(4):
                raise ValueError(f"Unexpected window shape or label in {path}")
            if not np.isfinite(values).all():
                rejected += 1
                continue
            signals.append(values)
            participants.append(path.stem)
            labels.append(int(condition[0] >= 2))
            positions.append(i / max(groups.ngroups - 1, 1))
            retained += 1
        if not retained:
            raise ValueError(f"No finite windows in {path}")

    output.mkdir(parents=True, exist_ok=True)
    x = np.stack(signals)
    people = np.array(participants)
    y = np.array(labels)
    position = np.array(positions)[:, None]
    assignments = np.array([split[person] for person in people])
    np.savez_compressed(output / "windows.npz", x=x, y=y, participant=people,
                        split=assignments, position=position, channels=CHANNELS)
    pd.DataFrame({"participant": ids, "split": [split[person] for person in ids]}).to_csv(
        output / "participants.csv", index=False
    )
    print(f"Prepared {len(x)} windows from {len(ids)} participants. Dropped {rejected} nonfinite windows.")
    return x, y, assignments, position


def validate(x, y, split, position):
    train = split == "train"
    validation = split == "validation"
    if len(np.unique(y[train])) != 2 or len(np.unique(y[validation])) != 2:
        raise ValueError("Training and validation each need both workload classes.")
    features = np.concatenate((x.mean(axis=1), x.std(axis=1),
                               x[:, -25:].mean(axis=1) - x[:, :25].mean(axis=1)), axis=1)
    models = {
        "signal_logistic_regression": (make_pipeline(StandardScaler(), LogisticRegression()), features),
        "window_order_only": (HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=16), position),
    }
    results = {}
    for name, (model, values) in models.items():
        model.fit(values[train], y[train])
        results[name] = {
            "balanced_accuracy": balanced_accuracy_score(y[validation], model.predict(values[validation])),
            "auroc": roc_auc_score(y[validation], model.predict_proba(values[validation])[:, 1]),
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    results = validate(*prepare(args.data, args.output, args.seed))
    report = json.dumps(results, indent=2)
    (args.output / "validation.json").write_text(report + "\n")
    print(report)
