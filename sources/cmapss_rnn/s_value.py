#!/usr/bin/env python3
"""Compute clean C-MAPSS RMSE and NASA asymmetric S-score.

Place this file in cmapss_fault_injection/cmapss_rnn/.
Compatible with Python 3.6 syntax and legacy PyTorch/NumPy.
Only load trusted checkpoints: torch.load may deserialize Python objects.
"""
import argparse
import importlib
import inspect
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SUBSETS = ("FD001", "FD002", "FD003", "FD004")


def load_checkpoint(path):
    import torch

    # NumPy 2.x checkpoints can refer to numpy._core, which was
    # named numpy.core in NumPy 1.x. Register process-local aliases.
    if np.__version__.split(".")[0] == "1":
        for suffix in ("", ".multiarray", ".numeric", "._multiarray_umath",
                       "._dtype", "._dtype_ctypes"):
            try:
                module = importlib.import_module("numpy.core" + suffix)
            except ImportError:
                continue
            sys.modules.setdefault("numpy._core" + suffix, module)

    kwargs = {"map_location": "cpu"}
    # Older torch.load versions forward unknown keywords to pickle.
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False

    return torch.load(str(path), **kwargs)


def s_score(predicted, actual):
    """NASA PHM score: overestimation is penalized more heavily."""
    pred = np.asarray(predicted, dtype=np.float64).reshape(-1)
    true = np.asarray(actual, dtype=np.float64).reshape(-1)
    if pred.shape != true.shape or not pred.size:
        raise ValueError("Predictions and targets must have the same nonzero length")
    if not np.isfinite(pred).all() or not np.isfinite(true).all():
        raise ValueError("Non-finite prediction or target")
    error = pred - true
    exponent = np.where(error < 0, -error / 13.0, error / 10.0)
    return float(np.expm1(exponent).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "--ckpt", type=Path,
                        default=ROOT / "models" / "rul_rnn1.pt")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "cmapss_data")
    parser.add_argument("--subset", choices=SUBSETS + ("all",), default="all")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error("Checkpoint not found: {}".format(args.checkpoint))

    from sources.cmapss_rnn.RNN import RNN
    from sources.cmapss_rnn.parse_data import process_cmapss_data
    from sources.cmapss_rnn.evaluate import evaluate, MAX_RUL

    ckpt = load_checkpoint(args.checkpoint)
    hp = ckpt["hyperparameters"]
    model = RNN(input_size=21, output_size=1,
                hidden_dim=hp["hidden_dim"], n_layers=hp["n_layers"])
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    subsets = SUBSETS if args.subset == "all" else (args.subset,)
    scores = []
    print("Checkpoint: {}".format(args.checkpoint.resolve()))
    print("RUL target cap: {} cycles".format(MAX_RUL))
    print("{:<8} {:>8} {:>12} {:>16}".format("Subset", "Samples", "RMSE", "S-score"))
    print("-" * 48)

    for subset in subsets:
        test = args.data_dir / ("test_" + subset + ".txt")
        rul = args.data_dir / ("RUL_" + subset + ".txt")
        for path in (test, rul):
            if not path.is_file():
                parser.error("Dataset file not found: {}".format(path))

        x, y = process_cmapss_data(
            test_file=str(test), rul_file=str(rul),
            is_train=False, seq_len=hp["seq_len"])

        # Match the repository's baseline evaluation.
        x = (x - ckpt["mean"]) / ckpt["std"]
        y = np.clip(y, 0, MAX_RUL).reshape(-1)
        if x.ndim != 3 or x.shape[-1] != 21 or len(x) != len(y):
            raise ValueError("Unexpected test shapes: {} / {}".format(x.shape, y.shape))
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Non-finite test data after normalization")

        rmse, pred = evaluate(model, x, y)
        # evaluate() already scales predictions back into cycles.
        score = s_score(pred, y)
        scores.append(score)
        print("{:<8} {:>8d} {:>12.4f} {:>16.4f}".format(
            subset, len(y), float(rmse), score))

    if len(scores) > 1:
        print("Total S-score (all evaluated samples): {:.4f}".format(sum(scores)))


if __name__ == "__main__":
    main()
