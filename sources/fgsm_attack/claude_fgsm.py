"""Offline FGSM robustness evaluation of the C-MAPSS benchmark.

Place in cmapss_fault_injection/fgsm_attack/. No training or checkpoint changes.
Inputs are perturbed only in memory; original model/data files are read-only.
Uses the repository's own model, parser and evaluation function.
"""
import argparse
import csv
import hashlib
import inspect
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sources.cmapss_rnn.RNN import RNN
from sources.cmapss_rnn.parse_data import process_cmapss_data
from sources.cmapss_rnn.evaluate import evaluate, MAX_RUL

EXPECTED = {
    "FD001": 15.1537,
    "FD002": 16.0132,
    "FD003": 16.5256,
    "FD004": 19.4066,
}


def load_checkpoint(path):
    """Only use this with your own trusted checkpoint (pickle format)."""
    if np.__version__.startswith("1."):
        sys.modules.setdefault("numpy._core", np.core)
        sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)

    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    ckpt = torch.load(str(path), **kwargs)
    hp = ckpt["hyperparameters"]
    model = RNN(input_size=21, output_size=1,
                hidden_dim=hp["hidden_dim"], n_layers=hp["n_layers"])
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, ckpt


def load_test_subset(data_dir, subset, ckpt):
    test_file = data_dir / ("test_" + subset + ".txt")
    rul_file = data_dir / ("RUL_" + subset + ".txt")
    for path in (test_file, rul_file):
        if not path.is_file():
            raise FileNotFoundError(str(path))
    x, y = process_cmapss_data(test_file=str(test_file),
                               rul_file=str(rul_file), is_train=False,
                               seq_len=ckpt["hyperparameters"]["seq_len"])
    # Exactly the normalization and cap used in test_model.py.
    x = (x - ckpt["mean"]) / ckpt["std"]
    y = np.clip(y, 0, MAX_RUL).reshape(-1)
    if x.ndim != 3 or x.shape[-1] != 21 or len(x) != len(y):
        raise ValueError("Unexpected test data shapes: {} / {}".format(x.shape, y.shape))
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite values in test data / normalization statistics")
    return x, y


def baseline(model, x, y, subset, tolerance):
    # Reuse original evaluation: model output is multiplied by MAX_RUL.
    rmse, pred = evaluate(model, x, y)
    rmse = float(rmse)
    pred = np.asarray(pred).reshape(-1)
    print("{} clean RMSE: {:.4f} (expected {:.4f})".format(
        subset, rmse, EXPECTED[subset]))
    if not np.isfinite(rmse) or abs(rmse - EXPECTED[subset]) > tolerance:
        raise RuntimeError(
            "{} baseline mismatch. Check checkpoint and original data before "
            "interpreting perturbed predictions.".format(subset))
    return rmse, pred


def fgsm(model, x, y, epsilon):
    """Standard untargeted FGSM; epsilon is in standardized input units."""
    x_tensor = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    target = torch.tensor(y / MAX_RUL, dtype=torch.float32).reshape(-1, 1)
    prediction, _ = model(x_tensor, None)
    loss = F.mse_loss(prediction, target)
    gradient, = torch.autograd.grad(loss, x_tensor)
    if not torch.isfinite(gradient).all():
        raise RuntimeError("Non-finite gradient")
    perturbed = x_tensor.detach() + epsilon * gradient.detach().sign()
    if not torch.isfinite(perturbed).all():
        raise RuntimeError("Non-finite perturbed input")
    return perturbed.numpy()


def save_predictions(path, subset, epsilon, y, clean, perturbed):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subset", "epsilon", "instance", "true_rul",
                         "clean_rul", "fgsm_rul"])
        for index, (actual, base, altered) in enumerate(zip(y, clean, perturbed), 1):
            writer.writerow([subset, epsilon, index,
                             float(actual), float(base), float(altered)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=ROOT / "models" / "rul_rnn1.pt")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "cmapss_data")
    parser.add_argument("--subset", choices=list(EXPECTED) + ["all"], default="FD001")
    parser.add_argument("--epsilon", type=float, default=0.05,
                        help="Perturbation magnitude in standardized sensor units")
    parser.add_argument("--tolerance", type=float, default=0.01,
                        help="Allowed baseline RMSE discrepancy, in cycles")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "fgsm_attack" / "outputs")
    args = parser.parse_args()
    if not np.isfinite(args.epsilon) or args.epsilon < 0:
        parser.error("--epsilon must be finite and nonnegative")
    if not np.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("--tolerance must be finite and nonnegative")
    checkpoint = args.ckpt.resolve()
    if not checkpoint.is_file():
        parser.error("Checkpoint not found: {}".format(checkpoint))
    print("Checkpoint: {}".format(checkpoint))
    print("SHA256: {}".format(hashlib.sha256(checkpoint.read_bytes()).hexdigest()))
    model, ckpt = load_checkpoint(checkpoint)
    print("Hyperparameters: {}".format(ckpt["hyperparameters"]))
    print("RUL cap: {}".format(MAX_RUL))
    print("Epsilon (standardized units): {}".format(args.epsilon))

    subsets = list(EXPECTED) if args.subset == "all" else [args.subset]
    clean_scores, fgsm_scores = [], []
    for subset in subsets:
        x, y = load_test_subset(args.data_dir, subset, ckpt)
        clean_rmse, clean = baseline(model, x, y, subset, args.tolerance)
        x_adv = fgsm(model, x, y, args.epsilon)
        rmse_adv, pred_adv = evaluate(model, x_adv, y)
        rmse_adv = float(rmse_adv)
        pred_adv = np.asarray(pred_adv).reshape(-1)
        if not np.isfinite(rmse_adv) or not np.isfinite(pred_adv).all():
            raise RuntimeError("Non-finite FGSM results")
        if args.epsilon == 0 and not np.allclose(clean, pred_adv, atol=1e-5):
            raise RuntimeError("Zero-epsilon sanity check failed")
        print("{} FGSM RMSE: {:.4f} cycles".format(subset, rmse_adv))
        path = args.out_dir / ("{}_eps_{:g}_predictions.csv".format(subset, args.epsilon))
        save_predictions(path, subset, args.epsilon, y, clean, pred_adv)
        print("Saved: {}".format(path))
        clean_scores.append(clean_rmse)
        fgsm_scores.append(rmse_adv)

    if args.subset == "all":
        print("Average clean RMSE: {:.4f}".format(np.mean(clean_scores)))
        print("Average FGSM RMSE: {:.4f}".format(np.mean(fgsm_scores)))


if __name__ == "__main__":
    main()
