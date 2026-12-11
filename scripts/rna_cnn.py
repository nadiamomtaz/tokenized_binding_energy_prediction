#!/usr/bin/env python3
"""Train a two-output CNN on paired RNA sequences, or predict with a saved model."""
import argparse
import csv
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from cnn_eval.compare_scores import ENERGY, KEY, SCORE, read_labels, read_rows, site_key

BASES = {"A": 1, "C": 2, "G": 3, "U": 4, "N": 5}
SEQUENCES = ("mirna_sequence", "target_sequence")
LABELS = (ENERGY, SCORE)


def tokenize(sequence):
    sequence = sequence.upper().replace("T", "U")
    if not sequence or set(sequence) - BASES.keys():
        raise ValueError("Sequences must contain A/C/G/U (T accepted) or N.")
    return tuple(BASES[base] for base in sequence)


def parse_tokens(value):
    tokens = tuple(int(token) for token in value.replace(",", " ").split())
    if not tokens or any(token not in BASES.values() for token in tokens):
        raise ValueError("Give unpadded token IDs in 1..5.")
    return tokens


def batch_sequences(sequences):
    return pad_sequence([torch.tensor(seq) for seq in sequences], batch_first=True)


def collate(rows):
    mirna, target, labels, kinds = zip(*rows)
    return batch_sequences(mirna), batch_sequences(target), torch.tensor(labels), kinds


def apply_convolution(inputs, convolution):
    # Sliding windows and a linear projection implement stride-one 1D convolution.
    # This uses a faster CPU kernel for the small channel and sequence sizes here.
    kernel = convolution.kernel_size[0]
    padding = convolution.padding[0]
    windows = F.pad(inputs, (padding, padding)).unfold(2, kernel, 1)
    windows = windows.transpose(1, 2).flatten(2)
    return F.linear(windows, convolution.weight.flatten(1), convolution.bias).transpose(1, 2)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(len(BASES), 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(32, 32, kernel_size=5, padding=2)

    def forward(self, tokens):
        mask = tokens.ne(0).unsqueeze(1)
        bases = F.one_hot(tokens, num_classes=len(BASES) + 1)[:, :, 1:]
        hidden = apply_convolution(bases.transpose(1, 2).float(), self.conv1).relu() * mask
        hidden = apply_convolution(hidden, self.conv2).relu() * mask
        maximum = hidden.masked_fill(~mask, -torch.inf).amax(dim=2)
        average = hidden.sum(dim=2) / mask.sum(dim=2)
        return torch.cat((maximum, average), dim=1)


class RNARegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.mirna = Encoder()
        self.target = Encoder()
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, mirna, target):
        return self.head(torch.cat((self.mirna(mirna), self.target(target)), dim=1))


def load_examples(args):
    energies, _ = read_labels(args.viennarna, ENERGY)
    scores, _ = read_labels(args.mirbench, SCORE)
    matched = energies.keys() & scores.keys()
    sequences = {}
    for row in read_rows(args.sequences, (*KEY, *SEQUENCES)):
        key = site_key(row)
        if key in matched:
            pair = tuple(tokenize(row[column]) for column in SEQUENCES)
            if key in sequences and sequences[key] != pair:
                raise ValueError(f"Conflicting sequence pairs for {key}")
            sequences[key] = pair
    if not sequences:
        raise ValueError("No sequence rows match the labeled site keys.")
    print(f"Using {len(sequences)} of {len(matched)} jointly labeled sites.")
    if len(sequences) != len(matched) and not args.allow_partial:
        raise ValueError("Provide all sequence pairs or use --allow-partial for a deliberate subset.")
    groups = {}
    column = KEY.index(args.group_by)
    for key, (mirna, target) in sequences.items():
        groups.setdefault(key[column], []).append(
            (mirna, target, (energies[key], scores[key]), key[-1])
        )
    return groups


def split_examples(groups, seed):
    names = sorted(groups)
    if len(names) < 3:
        raise ValueError("Need at least three distinct groups to split train, validation and test.")
    random.Random(seed).shuffle(names)
    n_holdout = max(1, round(len(names) * 0.15))
    assignments = (names[2 * n_holdout:], names[n_holdout:2 * n_holdout], names[:n_holdout])
    splits = []
    previously_seen = set()
    for split, group_names in zip(("train", "validation", "test"), assignments):
        assigned = [row for name in group_names for row in groups[name]]
        kept = [row for row in assigned if row[:2] not in previously_seen]
        if not kept:
            raise ValueError(f"{split} is empty after removing cross-split identical sequence pairs.")
        previously_seen.update(row[:2] for row in kept)
        splits.append(kept)
        print(f"{split}: {len(kept)} sites from {len(group_names)} assigned groups, "
              f"{len(assigned) - len(kept)} cross-split repeats removed")
    return splits


def metrics(predicted, actual):
    result = {}
    for index, name in enumerate(LABELS):
        errors = predicted[:, index] - actual[:, index]
        total = (actual[:, index] - actual[:, index].mean()).square().sum().item()
        squared = errors.square().sum().item()
        result[name] = {
            "mae": errors.abs().mean().item(),
            "rmse": errors.square().mean().sqrt().item(),
            "r2": 1 - squared / total if total else None,
        }
    return result


def train(args):
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Epoch count and batch size must both be positive.")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    train_rows, validation_rows, test_rows = split_examples(load_examples(args), args.seed)
    train_labels = torch.tensor([row[2] for row in train_rows])
    mean = train_labels.mean(dim=0)
    std = train_labels.std(dim=0, unbiased=False)
    scale = torch.where(std > 0, std, torch.ones_like(std))
    loaders = [
        DataLoader(rows, batch_size=args.batch_size, collate_fn=collate, shuffle=shuffle)
        for rows, shuffle in ((train_rows, True), (validation_rows, False), (test_rows, False))
    ]
    model = RNARegressor()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        for mirna, target, labels, _ in loaders[0]:
            optimizer.zero_grad()
            loss = F.mse_loss(model(mirna, target), (labels - mean) / scale)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            total_loss = 0.0
            for mirna, target, labels, _ in loaders[1]:
                total_loss += F.mse_loss(model(mirna, target), (labels - mean) / scale,
                                         reduction="sum").item()
            validation_loss = total_loss / (len(validation_rows) * len(LABELS))
        print(f"Epoch {epoch}: validation standardized MSE = {validation_loss:.5f}")
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_weights = {key: value.clone() for key, value in model.state_dict().items()}
    if not best_loss < float("inf"):
        raise ValueError("Training produced no finite validation loss.")

    kind_totals = {}
    for row, label in zip(train_rows, train_labels):
        kind_totals.setdefault(row[3], []).append(label)
    kind_means = {kind: torch.stack(labels).mean(dim=0) for kind, labels in kind_totals.items()}

    model.load_state_dict(best_weights)
    model.eval()
    with torch.inference_mode():
        predicted = torch.cat([model(mirna, target) * scale + mean
                               for mirna, target, _, _ in loaders[2]])
    actual = torch.tensor([row[2] for row in test_rows])
    kind_baseline = torch.stack([kind_means.get(row[3], mean) for row in test_rows])
    report = {
        "best_epoch": best_epoch,
        "group_by": args.group_by,
        "seed": args.seed,
        "test_sites": len(test_rows),
        "cnn": metrics(predicted, actual),
        "training_mean_baseline": metrics(mean.expand_as(actual), actual),
        "site_kind_mean_baseline": metrics(kind_baseline, actual),
    }
    args.model.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": best_weights, "mean": mean, "scale": scale}, args.model)
    summary = json.dumps(report, indent=2) + "\n"
    args.model.with_suffix(args.model.suffix + ".metrics.json").write_text(summary)
    print(summary, end="")


def predict(args):
    encode = parse_tokens if args.tokens else tokenize
    model = RNARegressor()
    saved = torch.load(args.model, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["weights"])
    model.eval()

    def predictions(rows):
        mirna, target = zip(*[(encode(row[SEQUENCES[0]]), encode(row[SEQUENCES[1]]))
                             for row in rows])
        with torch.inference_mode():
            values = model(batch_sequences(mirna), batch_sequences(target))
            return (values * saved["scale"] + saved["mean"]).tolist()

    if args.input:
        if not args.output or args.mirna or args.target:
            raise ValueError("For batch prediction, give --input and --output only.")
        if args.input.resolve() == args.output.resolve():
            raise ValueError("Use different paths for the input and output.")
        rows = list(read_rows(args.input, SEQUENCES))
        if not rows:
            raise ValueError("The input TSV has no sequence rows.")
        prediction_fields = tuple(f"predicted {name}" for name in LABELS)
        if set(prediction_fields) & rows[0].keys():
            raise ValueError("The input already contains prediction columns.")
        with args.output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[*rows[0], *prediction_fields],
                                    delimiter="\t")
            writer.writeheader()
            for start in range(0, len(rows), 128):
                batch = rows[start:start + 128]
                for row, values in zip(batch, predictions(batch)):
                    writer.writerow({**row, **dict(zip(prediction_fields, values))})
    else:
        if not args.mirna or not args.target or args.output:
            raise ValueError("For a single prediction, give --mirna and --target.")
        row = dict(zip(SEQUENCES, (args.mirna, args.target)))
        print(json.dumps(dict(zip(LABELS, predictions([row])[0])), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    training = commands.add_parser("train", help="fit and evaluate the two regression outputs")
    for option in ("mirbench", "viennarna", "sequences", "model"):
        training.add_argument(f"--{option}", required=True, type=Path)
    training.add_argument("--group-by", choices=("gene", "refseq_id", "miRNA"), default="gene")
    training.add_argument("--epochs", type=int, default=20)
    training.add_argument("--batch-size", type=int, default=128)
    training.add_argument("--threads", type=int, default=2)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--allow-partial", action="store_true")
    training.set_defaults(run=train)

    inference = commands.add_parser("predict", help="predict from raw sequences or token IDs")
    inference.add_argument("--model", required=True, type=Path)
    inference.add_argument("--mirna")
    inference.add_argument("--target")
    inference.add_argument("--input", type=Path)
    inference.add_argument("--output", type=Path)
    inference.add_argument("--tokens", action="store_true")
    inference.set_defaults(run=predict)
    args = parser.parse_args()
    try:
        args.run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()