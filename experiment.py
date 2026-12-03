"""Run participant- and block-disjoint evaluation using the cached Tufts windows."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 2027
BLOCK_ORDER = np.array([0, 1, 2, 3, 1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2])
BUDGETS = ("full", "reduced")


def recover_blocks(data_dir, participants, labels, eligible):
    files = {path.stem: path for path in data_dir.rglob("*.csv")}
    blocks = np.full(len(labels), -1)
    for person in np.unique(participants[eligible]):
        rows = np.flatnonzero(participants == person)
        frame = pd.read_csv(files[person], usecols=["chunk", "label"])
        conditions = frame.groupby("chunk", sort=True)["label"].first().to_numpy()
        if len(conditions) != len(rows):
            raise ValueError(f"Window count mismatch for {person}")
        starts = np.r_[True, conditions[1:] != conditions[:-1]]
        if not np.array_equal(conditions[starts], BLOCK_ORDER):
            raise ValueError(f"Unexpected block order for {person}")
        if not np.array_equal(conditions >= 2, labels[rows]):
            raise ValueError(f"Window label mismatch for {person}")
        blocks[rows] = np.cumsum(starts) - 1
    return blocks


def sample_windows(mask, people, blocks, stride):
    return np.concatenate([
        np.flatnonzero(mask & (people == person) & (blocks == block))[::stride]
        for person in np.unique(people[mask])
        for block in np.unique(blocks[mask & (people == person)])
    ])


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(80, 32)
        self.position = nn.Parameter(torch.zeros(1, 15, 32))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 32))
        layer = nn.TransformerEncoderLayer(
            32, 4, dim_feedforward=64, dropout=0.1, batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)

    def forward(self, signals, mask=None):
        tokens = self.projection(signals.reshape(-1, 15, 80))
        if mask is not None:
            tokens = torch.where(mask.unsqueeze(-1), self.mask_token, tokens)
        return self.transformer(tokens + self.position)


def new_encoder():
    torch.manual_seed(SEED)
    return Encoder()


def pretrain(signals, epochs):
    encoder = new_encoder()
    decoder = nn.Linear(32, 80)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()), lr=1e-3
    )
    loader = DataLoader(
        TensorDataset(signals), batch_size=64, shuffle=True,
        generator=torch.Generator().manual_seed(SEED + 3),
    )
    mask_rng = torch.Generator().manual_seed(SEED + 4)
    for _ in range(epochs):
        for (batch,) in loader:
            starts = torch.randint(0, 12, (len(batch), 1), generator=mask_rng)
            positions = torch.arange(15).unsqueeze(0)
            mask = (positions >= starts) & (positions < starts + 4)
            optimizer.zero_grad()
            targets = batch.reshape(-1, 15, 80)
            predicted = decoder(encoder(batch, mask))
            loss = nn.functional.mse_loss(predicted[mask], targets[mask])
            loss.backward()
            optimizer.step()
    return encoder


def fine_tune(encoder, signals, labels, evaluate, epochs):
    torch.manual_seed(SEED + 1)
    head = nn.Linear(32, 1)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(head.parameters()), lr=1e-3
    )
    loader = DataLoader(
        TensorDataset(signals, torch.as_tensor(labels, dtype=torch.float32)),
        batch_size=64, shuffle=True,
        generator=torch.Generator().manual_seed(SEED + 2),
    )
    encoder.train()
    for _ in range(epochs):
        for batch, targets in loader:
            optimizer.zero_grad()
            logits = head(encoder(batch).mean(dim=1)).squeeze(-1)
            nn.functional.binary_cross_entropy_with_logits(logits, targets).backward()
            optimizer.step()

    encoder.eval()
    head.eval()
    with torch.inference_mode():
        return torch.cat([
            head(encoder(batch).mean(dim=1)).squeeze(-1).sigmoid()
            for batch in evaluate.split(64)
        ]).numpy()


def run(args):
    torch.set_num_threads(2)
    with np.load(args.output / "windows.npz", allow_pickle=False) as cache:
        signals, people, splits, labels = (
            cache[key] for key in ("x", "participant", "split", "y")
        )
    eligible = (splits == "train") | (splits == args.split)
    blocks = recover_blocks(args.data, people, labels, eligible)
    train_people = np.unique(people[splits == "train"])
    if len(train_people) < args.reduced_participants:
        raise ValueError("Reduced label budget exceeds the number of training participants.")
    reduced = np.random.default_rng(SEED).choice(
        train_people, args.reduced_participants, replace=False
    )
    predictions = []
    for first in range(0, 16, 4):
        group = f"{first + 1}-{first + 4}"
        holdout = (blocks >= first) & (blocks < first + 4)
        train_mask = (splits == "train") & ~holdout
        eval_mask = (splits == args.split) & holdout
        if args.logistic:
            def features(rows):
                x = signals[rows]
                return np.concatenate([
                    x.mean(axis=1), x.std(axis=1),
                    x[:, -25:].mean(axis=1) - x[:, :25].mean(axis=1),
                ], axis=1)
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            model.fit(features(train_mask), labels[train_mask])
            probability = model.predict_proba(features(eval_mask))[:, 1]
            predictions.append({
                "blocks": group,
                "balanced_accuracy": balanced_accuracy_score(labels[eval_mask], probability >= .5),
                "auroc": roc_auc_score(labels[eval_mask], probability),
            })
            continue
        train = sample_windows(train_mask, people, blocks, args.stride)
        evaluation = sample_windows(eval_mask, people, blocks, args.stride)
        mean = signals[train].mean(axis=(0, 1), keepdims=True)
        scale = signals[train].std(axis=(0, 1), keepdims=True).clip(min=1e-6)
        train_x = torch.from_numpy((signals[train] - mean) / scale).float()
        eval_x = torch.from_numpy((signals[evaluation] - mean) / scale).float()
        pretrained = pretrain(train_x, args.epochs)
        for budget in BUDGETS:
            keep = np.ones(len(train), dtype=bool) if budget == "full" else np.isin(people[train], reduced)
            probabilities = [
                fine_tune(encoder, train_x[keep], labels[train][keep], eval_x, args.epochs)
                for encoder in (new_encoder(), deepcopy(pretrained))
            ]
            predictions.append(pd.DataFrame({
                "participant": people[evaluation], "blocks": group, "budget": budget,
                "label": labels[evaluation], "scratch_probability": probabilities[0],
                "pretrained_probability": probabilities[1],
            }))
            print(f"{args.split} blocks {group}, {budget}: {keep.sum()} labeled windows", flush=True)
    if args.logistic:
        pd.DataFrame(predictions).to_csv(args.output / f"{args.split}_block_logistic.csv", index=False)
    else:
        pd.concat(predictions, ignore_index=True).to_csv(
            args.output / f"{args.split}_predictions.csv", index=False
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--reduced-participants", type=int, default=10)
    parser.add_argument("--logistic", action="store_true")
    args = parser.parse_args()
    if min(args.stride, args.epochs, args.reduced_participants) < 1:
        parser.error("Stride, epochs, and reduced participant count must be positive.")
    run(args)
