#!/usr/bin/env python3
"""Evaluate the supplied BPE and pairwise encoders against the original labels."""
import argparse
import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from rna_cnn import BASES, LABELS, apply_convolution, load_examples, metrics, split_examples
from tokenizers.bpe_mirna import apply_bpe, train_bpe
from tokenizers.onehot_mirna_pairs import encode_pair_matrix

BASE_BY_ID = {value: base for base, value in BASES.items()}


@lru_cache(maxsize=16384)
def sequence(ids):
    return "".join(BASE_BY_ID[token] for token in ids)


class TokenCNN(nn.Module):
    def __init__(self, vocab_size=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 12, padding_idx=0) if vocab_size else None
        self.first = nn.Conv1d(12 if vocab_size else 16, 24, 5, padding=2)
        self.second = nn.Conv1d(12, 24, 5, padding=2) if vocab_size else None
        self.head = nn.Sequential(nn.Linear(96 if vocab_size else 48, 48),
                                  nn.ReLU(), nn.Linear(48, 2))

    def pool(self, features, mask, layer):
        mask = mask.unsqueeze(1)
        hidden = apply_convolution(features, layer).relu() * mask
        maximum = hidden.amax(dim=2)
        average = hidden.sum(dim=2) / mask.sum(dim=2).clamp_min(1)
        return torch.cat((maximum, average), dim=1)

    def forward(self, first, second=None):
        if self.embedding is None:
            return self.head(self.pool(first.float(), first.any(dim=1), self.first))
        mirna = self.pool(self.embedding(first).transpose(1, 2), first.ne(0), self.first)
        target = self.pool(self.embedding(second).transpose(1, 2), second.ne(0), self.second)
        return self.head(torch.cat((mirna, target), dim=1))


def encode_splits(splits, method, pair_length):
    if method == "pairwise":
        encoded = []
        for rows in splits:
            matrices = np.empty((len(rows), 16, pair_length), dtype=np.int8)
            for index, (mirna, target, _, _) in enumerate(rows):
                matrices[index] = encode_pair_matrix(
                    sequence(mirna), sequence(target), pair_length=pair_length
                )
            encoded.append((torch.from_numpy(matrices),))
        return encoded, {"pair_length": pair_length}

    mature = sorted({sequence(row[0]) for row in splits[0]})
    merges = train_bpe(mature)
    vocab = {token: index for index, token in enumerate(sorted(set(BASES) | set(merges)), 1)}

    @lru_cache(maxsize=16384)
    def encode(ids):
        return torch.tensor([vocab[token] for token in apply_bpe(sequence(ids), merges)],
                            dtype=torch.long)

    return [
        tuple(pad_sequence([encode(row[strand]) for row in rows], batch_first=True)
              for strand in (0, 1))
        for rows in splits
    ], {"vocab": vocab, "merges": merges, "unique_training_mature_sequences": len(mature)}


def regression_metrics(predicted, actual):
    results = metrics(predicted, actual)
    for column, label in enumerate(LABELS):
        reference = actual[:, column].double()
        nonzero = reference.ne(0)
        absolute_error = (predicted[:, column].double() - reference).abs()
        percentages = 100 * absolute_error[nonzero] / reference[nonzero].abs()
        results[label].update(
            mape_percent=percentages.mean().item() if percentages.numel() else None,
            median_absolute_percentage_error=(
                percentages.quantile(0.5).item() if percentages.numel() else None
            ),
            percentage_error_sites=percentages.numel(),
            zero_reference_sites=reference.numel() - percentages.numel(),
        )
    return results


def fit(splits, args, method):
    torch.manual_seed(args.seed)
    inputs, encoder = encode_splits(splits, method, args.pair_length)
    labels = [torch.tensor([row[2] for row in rows]) for rows in splits]
    mean = labels[0].mean(dim=0)
    std = labels[0].std(dim=0, unbiased=False)
    scale = torch.where(std > 0, std, torch.ones_like(std))
    standardized = [(values - mean) / scale for values in labels]
    vocab_size = len(encoder["vocab"]) + 1 if method == "bpe" else None
    model = TokenCNN(vocab_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    best_loss = float("inf")
    validation_curve = []

    @torch.inference_mode()
    def infer(split):
        model.eval()
        return torch.cat([
            model(*(values[start:start + args.batch_size] for values in inputs[split]))
            for start in range(0, len(labels[split]), args.batch_size)
        ])

    for epoch in range(1, args.epochs + 1):
        model.train()
        for indices in torch.randperm(len(labels[0])).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            predicted = model(*(values[indices] for values in inputs[0]))
            F.mse_loss(predicted, standardized[0][indices]).backward()
            optimizer.step()
        loss = F.mse_loss(infer(1), standardized[1]).item()
        validation_curve.append(loss)
        print(f"{method} epoch {epoch}: validation standardized MSE {loss:.5f}", flush=True)
        if loss < best_loss:
            best_loss = loss
            best_epoch = epoch
            best_weights = {key: value.clone() for key, value in model.state_dict().items()}

    if best_loss == float("inf"):
        raise ValueError(f"No finite validation loss for {method}.")
    model.load_state_dict(best_weights)
    test = labels[2]
    result = {
        "encoding": method,
        "encoder_settings": encoder,
        "best_epoch": best_epoch,
        "validation_standardized_mse": validation_curve,
        "group_by": "gene",
        "seed": args.seed,
        "test_sites": len(test),
        "cnn": regression_metrics(infer(2) * scale + mean, test),
        "training_mean_baseline": regression_metrics(mean.expand_as(test), test),
    }
    report = args.out_dir / f"{method}.metrics.json"
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("mirbench", "viennarna", "sequences", "out-dir"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--encoding", choices=("bpe", "pairwise", "both"), default="both")
    parser.add_argument("--pair-length", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.pair_length, args.epochs, args.batch_size, args.threads) < 1:
        parser.error("Length, epochs, batch size and threads must be positive.")
    torch.set_num_threads(args.threads)
    data_args = SimpleNamespace(mirbench=args.mirbench, viennarna=args.viennarna,
                                sequences=args.sequences, group_by="gene", allow_partial=False)
    splits = split_examples(load_examples(data_args), args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    methods = ("pairwise", "bpe") if args.encoding == "both" else (args.encoding,)
    for method in methods:
        fit(splits, args, method)


if __name__ == "__main__":
    main()
