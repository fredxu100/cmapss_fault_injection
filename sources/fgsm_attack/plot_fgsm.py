"""Plot the saved offline benchmark results; does not load or modify a model."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def rmse(prediction, actual):
    return float(np.sqrt(np.mean((prediction - actual) ** 2)))


def draw(ax, instance, true, pred, title, ylim):
    ax.plot(instance, true, color="#007C83", label="True RUL", linewidth=1.6)
    ax.plot(instance, pred, color="#D65C51", label="Predicted RUL", linewidth=1.5)
    ax.set_title("{} (RMSE: {:.4f} cycles)".format(title, rmse(pred, true)))
    ax.set_ylabel("RUL (cycles)")
    ax.set_xlabel("Test engine instance")
    ax.set_ylim(*ylim)
    ax.grid(alpha=0.23)
    ax.legend(loc="best")
    ax.margins(x=0.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", choices=["FD001", "FD002", "FD003", "FD004"],
                        default="FD001")
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--csv", type=Path, default=None,
                        help="Override the CSV path")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "fgsm_attack" / "outputs")
    args = parser.parse_args()
    path = args.csv or args.out_dir / (
        "{}_eps_{:g}_predictions.csv".format(args.subset, args.epsilon))
    if not path.is_file():
        parser.error("Missing results CSV: {}. Run fgsm_rnn.py first.".format(path))

    data = np.atleast_1d(np.genfromtxt(str(path), delimiter=",", names=True,
                                      dtype=None, encoding="utf-8"))
    subset = str(data["subset"][0])
    epsilon = float(data["epsilon"][0])
    if not np.all(data["subset"] == subset) or not np.allclose(data["epsilon"], epsilon):
        parser.error("CSV must contain one dataset and perturbation setting")
    instance, true, clean, perturbed = (
        data[field].astype(float) for field in
        ("instance", "true_rul", "clean_rul", "fgsm_rul"))
    if not all(np.isfinite(a).all() for a in (instance, true, clean, perturbed)):
        parser.error("CSV contains non-finite values")
    low = min(0.0, true.min(), clean.min(), perturbed.min())
    high = max(125.0, true.max(), clean.max(), perturbed.max())
    pad = 0.04 * (high - low)
    ylim = (low - pad, high + pad)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "{}_eps_{:g}".format(subset, epsilon)
    settings = [(clean, "(a) Clean RNN", "figure1_clean"),
                (perturbed, "(b) RNN under FGSM (epsilon = {:g})".format(epsilon),
                 "figure2_fgsm")]
    for pred, title, name in settings:
        fig, ax = plt.subplots(figsize=(12, 4.5))
        draw(ax, instance, true, pred, subset + " - " + title, ylim)
        fig.tight_layout()
        out = args.out_dir / (prefix + "_" + name + ".png")
        fig.savefig(str(out), dpi=220, bbox_inches="tight")
        plt.close(fig)
        print("Saved: {}".format(out))

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, sharey=True)
    for ax, (pred, title, _) in zip(axes, settings):
        draw(ax, instance, true, pred, subset + " - " + title, ylim)
    axes[0].set_xlabel("")
    fig.tight_layout()
    out = args.out_dir / (prefix + "_comparison.png")
    fig.savefig(str(out), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("Saved: {}".format(out))


if __name__ == "__main__":
    main()
