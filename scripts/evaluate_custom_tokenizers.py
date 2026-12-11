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
from time import perf_counter

from cnn_eval.compare_scores import percentiles
from cnn_eval.rna_cnn import BASES, LABELS, apply_convolution, load_examples, metrics, split_examples
from cnn_eval.tokenizers.bpe_mirna import apply_bpe, train_bpe
from cnn_eval.tokenizers.onehot_mirna_pairs import encode_pair_matrix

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


class BloomCNN(nn.Module):
    def __init__(self, vocabulary_size):
        super().__init__()
        self.features = nn.Conv1d(2, 12, 5, padding=2)
        self.head = nn.Sequential(nn.Linear(12 * vocabulary_size, 48), nn.ReLU(),
                                  nn.Linear(48, 2))

    def forward(self, mirna, target):
        inputs = torch.stack((mirna, target), dim=1).float()
        return self.head(apply_convolution(inputs, self.features).relu().flatten(1))


def encode_wordpiece_splits(splits, mature):
    from cnn_eval.tokenizers.wordpiece_mirna import encode_wordpiece, train_wordpiece

    vocabulary = train_wordpiece(mature)
    vocab = {token: index for index, token in enumerate(vocabulary, 1)}

    @lru_cache(maxsize=16384)
    def encode(ids):
        return torch.tensor([vocab[token] for token in encode_wordpiece(sequence(ids), vocabulary)])

    return [
        tuple(pad_sequence([encode(row[strand]) for row in rows], batch_first=True)
              for strand in (0, 1))
        for rows in splits
    ], {"vocab": vocab, "max_token_length": 8, "unique_training_mature_sequences": len(mature)}


def encode_bloom_splits(splits, mature):
    from cnn_eval.tokenizers.bpe_bloom_mirna import UNKNOWN_TOKEN, build_presence_matrix

    merges = train_bpe(mature)
    vocabulary = sorted({token for seq in mature for token in apply_bpe(seq, merges)}
                        | {UNKNOWN_TOKEN})
    vocabulary_set = set(vocabulary)
    false_positive_rate = 0.01

    @lru_cache(maxsize=65536)
    def presence(tokens):
        return build_presence_matrix([list(tokens)], vocabulary, false_positive_rate)[0]

    @lru_cache(maxsize=16384)
    def encode(ids):
        tokens = apply_bpe(sequence(ids), merges)
        return presence(frozenset(t if t in vocabulary_set else UNKNOWN_TOKEN for t in tokens))

    return [
        tuple(torch.from_numpy(np.asarray([encode(row[strand]) for row in rows], dtype=np.uint8))
              for strand in (0, 1))
        for rows in splits
    ], {"token_vocabulary": vocabulary, "merge_tokens": merges,
        "false_positive_rate": false_positive_rate, "unique_training_mature_sequences": len(mature)}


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
    if method == "wordpiece":
        return encode_wordpiece_splits(splits, mature)
    if method == "bpe_bloom":
        return encode_bloom_splits(splits, mature)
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


def ranking_comparison(reference, predicted):
    def summarize(values):
        energy = np.asarray(percentiles((-values[:, 0]).tolist()))
        score = np.asarray(percentiles(values[:, 1].tolist()))
        signed_gap = score - energy
        rho = (float(np.corrcoef(energy, score)[0, 1])
               if np.ptp(energy) and np.ptp(score) else None)
        return {
            "mean_absolute_gap_pp": float(np.abs(signed_gap).mean()),
            "median_absolute_gap_pp": float(np.median(np.abs(signed_gap))),
            "spearman_rho": rho,
        }, signed_gap

    full, full_gap = summarize(reference)
    tokenized, tokenized_gap = summarize(predicted)
    return {
        "full_sequence_packages": full,
        "tokenized_cnn_predictions": tokenized,
        "mean_absolute_gap_change_pp": (
            tokenized["mean_absolute_gap_pp"] - full["mean_absolute_gap_pp"]
        ),
        "mean_absolute_per_site_signed_gap_error_pp": float(
            np.abs(tokenized_gap - full_gap).mean()
        ),
    }


def fit(splits, args, method):
    torch.manual_seed(args.seed)
    start = perf_counter()
    inputs, encoder = encode_splits(splits, method, args.pair_length)
    elapsed = perf_counter() - start

    size_bytes = sum(
        tensor.numel() * tensor.element_size()
        for split in inputs
        for tensor in split
    )
    print(f"{method}: encoding {elapsed:.3f}s, features {size_bytes / 1024**2:.2f} MiB")
    labels = [torch.tensor([row[2] for row in rows]) for rows in splits]
    mean = labels[0].mean(dim=0)
    std = labels[0].std(dim=0, unbiased=False)
    scale = torch.where(std > 0, std, torch.ones_like(std))
    standardized = [(values - mean) / scale for values in labels]
    vocab_size = len(encoder["vocab"]) + 1 if "vocab" in encoder else None
    model = (BloomCNN(len(encoder["token_vocabulary"])) if method == "bpe_bloom"
             else TokenCNN(vocab_size))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    best_loss = float("inf")
    best_epoch = 0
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
            if args.save_models:
                torch.save(
                    {"weights": best_weights, "mean": mean, "scale": scale, "encoding": method,
                     "encoder_settings": encoder, "epoch": best_epoch},
                    args.out_dir / f"{method}.pt",
                )
        if args.earlystop is not None and epoch - best_epoch >= args.earlystop:
            print(f"{method}: stopped at epoch {epoch}, best epoch {best_epoch}", flush=True)
            break

    if best_loss == float("inf"):
        raise ValueError(f"No finite validation loss for {method}.")
    model.load_state_dict(best_weights)
    test = labels[2]
    predicted_test = infer(2) * scale + mean
    result = {
        "encoding": method,
        "encoder_settings": encoder,
        "best_epoch": best_epoch,
        "epochs_run": len(validation_curve),
        "early_stopping_earlystop": args.earlystop,
        "best_validation_standardized_mse": best_loss,
        "validation_standardized_mse": validation_curve,
        "group_by": "gene",
        "seed": args.seed,
        "test_sites": len(test),
        "cnn": regression_metrics(predicted_test, test),
        "between_output_rank_comparison": ranking_comparison(test, predicted_test),
        "training_mean_baseline": regression_metrics(mean.expand_as(test), test),
    }
    report = args.out_dir / f"{method}.metrics.json"
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("mirbench", "viennarna", "sequences", "out-dir"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--encoding", choices=("bpe", "pairwise", "both", "wordpiece", "bpe_bloom", "new", "all"), default="both")
    parser.add_argument("--pair-length", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--earlystop", type=int,
                        help="stop after this many epochs without a validation improvement")
    parser.add_argument("--save-models", action="store_true",
                        help="save the best validation checkpoint for each encoding")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.pair_length, args.epochs, args.batch_size, args.threads) < 1:
        parser.error("Length, epochs, batch size and threads must be positive.")
    if args.earlystop is not None and args.earlystop < 1:
        parser.error("earlystop must be positive.")
    torch.set_num_threads(args.threads)
    data_args = SimpleNamespace(mirbench=args.mirbench, viennarna=args.viennarna,
                                sequences=args.sequences, group_by="gene", allow_partial=False)
    splits = split_examples(load_examples(data_args), args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    methods = {
        "both": ("pairwise", "bpe"),
        "new": ("bpe_bloom", "wordpiece"),
        "all": ("pairwise", "bpe", "bpe_bloom", "wordpiece"),
    }.get(args.encoding, (args.encoding,))
    for method in methods:
        fit(splits, args, method)


if __name__ == "__main__":
    main()
