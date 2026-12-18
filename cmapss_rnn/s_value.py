"""Evaluate clean C-MAPSS RUL checkpoints with RMSE and NASA S-score.

Place this file at the cmapss_fault_injection repository root, then run:
    python baseline_s_score.py
    python baseline_s_score.py --checkpoint models/rul_rnn2.pt

Loads only a trusted local checkpoint. Does not train or modify the model/data.
Uses capped labels (0..125 cycles) to match the repository's test_model.py.
Reference: Saxena et al., Damage Propagation Modeling for Aircraft Engine
Prognostics (2008), asymmetric scoring function.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def nasa_s_score(predicted, actual):
    """Return sum of asymmetric penalties; errors are predicted - actual."""
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)
    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    if predicted.shape != actual.shape or actual.size == 0:
        raise ValueError('Predictions and labels must have the same nonzero size')
    if not np.isfinite(predicted).all() or not np.isfinite(actual).all():
        raise ValueError('Predictions and labels must be finite')
    d = predicted - actual
    exponent = np.where(d < 0, -d / 13.0, d / 10.0)
    with np.errstate(over='raise', invalid='raise'):
        return float(np.expm1(exponent).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path,
                        default=ROOT / 'models' / 'rul_rnn1.pt')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'cmapss_data')
    parser.add_argument('--output', type=Path, default=ROOT / 'baseline_metrics.csv')
    args = parser.parse_args()

    import torch
    from cmapss_rnn.RNN import RNN
    from cmapss_rnn.parse_data import process_cmapss_data
    from cmapss_rnn.evaluate import evaluate, MAX_RUL

    # checkpoints contain NumPy arrays and model weights; only load your own files.
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    hp = checkpoint['hyperparameters']
    mean = np.asarray(checkpoint['mean'])
    std = np.asarray(checkpoint['std'])
    if mean.shape != (21,) or std.shape != (21,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError('Invalid checkpoint normalization statistics')
    rnn = RNN(input_size=21, output_size=1, hidden_dim=hp['hidden_dim'], n_layers=hp['n_layers'])
    rnn.load_state_dict(checkpoint['model'], strict=True)
    rnn.eval()
    rows = []
    all_pred, all_actual = [], []
    for fd in ('FD001', 'FD002', 'FD003', 'FD004'):
        x, y = process_cmapss_data(test_file=args.data_dir / f'test_{fd}.txt',
                                   rul_file=args.data_dir / f'RUL_{fd}.txt',
                                   seq_len=hp['seq_len'], is_train=False)
        x = (x - mean) / std
        y = np.clip(y, 0, MAX_RUL).reshape(-1)
        rmse, pred = evaluate(rnn, x, y)
        pred = np.asarray(pred, dtype=np.float64).reshape(-1)
        score = nasa_s_score(pred, y)
        rows.append(dict(dataset=fd, n_engines=len(y), rmse=float(rmse), s_score=score, mean_s_score=score/len(y), rul_cap=MAX_RUL))
        all_pred.append(pred)
        all_actual.append(y)
        print(f'{fd}: n={len(y)}, RMSE={rmse:.4f}, S-score={score:.4f}, mean S-score={score/len(y):.4f}')

    pred, y = np.concatenate(all_pred), np.concatenate(all_actual)
    total_score = nasa_s_score(pred, y)
    pooled_rmse = math.sqrt(float(np.mean((pred-y)**2)))
    print(f'Mean subset RMSE (repository convention): {np.mean([r["rmse"] for r in rows]):.4f}')
    print(f'Pooled RMSE: {pooled_rmse:.4f}; total S-score: {total_score:.4f}; mean S-score: {total_score/len(y):.4f}')
    rows.append(dict(dataset='POOLED', n_engines=len(y), rmse=pooled_rmse, s_score=total_score, mean_s_score=total_score/len(y), rul_cap=MAX_RUL))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['dataset','n_engines','rmse','s_score','mean_s_score','rul_cap'])
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
