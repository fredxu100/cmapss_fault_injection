"""FGSM on the CMAPSS RUL RNN checkpoint.

Assumptions (check against RNN.py / parse_data.py):
  * nn.RNN with tanh, batch_first, and fc applied to the last time step
  * inputs are the 21 sensors, standardized as (x - mean) / std
  * eps is in standardized units (0.1 = 0.1 standard deviation)
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# script lives in cmapss_fault_injection/cmapss_rnn/fgsm_attack/
RNN_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = next((d / "cmapss_data" for d in (RNN_DIR.parent, RNN_DIR)
                 if (d / "cmapss_data").is_dir()), RNN_DIR.parent / "cmapss_data")


class Net(nn.Module):
    def __init__(self, hidden, layers):
        super().__init__()
        self.rnn = nn.RNN(21, hidden, layers, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1]).squeeze(-1)


def load_windows(path, mean, std, seq_len):
    data = np.loadtxt(path)
    windows = []
    for unit in np.unique(data[:, 0]):
        s = data[data[:, 0] == unit, 5:26]  # 21 sensor columns
        s = (s - mean) / np.where(std < 1e-8, 1.0, std)
        if len(s) < seq_len:  # pad short histories with the first cycle
            s = np.vstack([np.repeat(s[:1], seq_len - len(s), axis=0), s])
        windows.append(s[-seq_len:])
    return torch.tensor(np.stack(windows), dtype=torch.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=RNN_DIR / "models" / "rul_rnn1.pt")
    p.add_argument("--test", default=DATA_DIR / "test_FD001.txt")
    p.add_argument("--rul", default=DATA_DIR / "RUL_FD001.txt")
    p.add_argument("--cap", type=float, help="RUL cap used in training, if any")
    p.add_argument("--eps", type=float, nargs="+",
                   default=[0.0, 0.01, 0.05, 0.1, 0.2])
    args = p.parse_args()

    # weights_only=False because of the numpy arrays: only load your own files
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hp = ckpt["hyperparameters"]
    model = Net(hp["hidden_dim"], hp["n_layers"])
    model.load_state_dict(ckpt["model"])
    model.eval()

    x = load_windows(args.test, ckpt["mean"], ckpt["std"], hp["seq_len"])
    y = torch.tensor(np.loadtxt(args.rul), dtype=torch.float32)
    if args.cap:
        y = y.clamp(max=args.cap)

    x_req = x.clone().requires_grad_(True)
    loss = nn.functional.mse_loss(model(x_req), y)
    grad, = torch.autograd.grad(loss, x_req)

    for eps in args.eps:
        with torch.no_grad():
            pred = model(x + eps * grad.sign())
        rmse = torch.sqrt(torch.mean((pred - y) ** 2)).item()
        print(f"eps={eps:.3f}  RMSE={rmse:.3f}  mean pred={pred.mean():.2f}")


if __name__ == "__main__":
    main()