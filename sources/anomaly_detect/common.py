"""Shared CSV loading, calibration and reporting for offline sensor diagnostics."""
import argparse
import csv
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SENSORS = ['s{}'.format(i) for i in range(1, 22)]
OP = ['os1', 'os2', 'os3']
RAW_COLUMNS = ['unit', 'time'] + OP + SENSORS
RTOL = 1e-7

def paths(directory, pattern):
    return sorted(directory.glob(pattern), key=lambda p: int(p.stem.rsplit('_', 1)[1]))

def load_csv(path):
    df = pd.read_csv(str(path))
    required = ['unit', 'time'] + SENSORS
    if not set(required).issubset(df.columns):
        raise ValueError('{}: missing sensor or metadata columns'.format(path))
    # The exported statistics row has neither a unit nor a cycle.
    df = df.loc[df['unit'].notna() | df['time'].notna(), required].copy()
    return validate(df, path)

def validate(df, path):
    df = df.apply(pd.to_numeric, errors='raise')
    if df.empty or not np.isfinite(df.values).all():
        raise ValueError('{}: empty or nonfinite measurement rows'.format(path))
    df = df.sort_values(['unit', 'time']).reset_index(drop=True)
    if df.duplicated(['unit', 'time']).any():
        raise ValueError('{}: duplicate engine/cycle'.format(path))
    return df

def load_train(path):
    df = pd.read_csv(str(path), sep=r'\s+', header=None)
    if df.shape[1] != len(RAW_COLUMNS):
        raise ValueError('{}: expected 26 raw C-MAPSS columns'.format(path))
    df.columns = RAW_COLUMNS
    return validate(df[['unit', 'time'] + SENSORS], path)

def parser(method):
    p = argparse.ArgumentParser(description='Offline {} detection for C-MAPSS CSVs'.format(method))
    p.add_argument('--attack-dir', type=Path, default=ROOT/'resultsRUL'/'FGSM')
    p.add_argument('--clean-dir', type=Path, default=ROOT/'resultsRUL'/'RNN')
    p.add_argument('--train-file', type=Path, default=None,
                   help='Optional clean raw C-MAPSS training file for independent calibration.')
    p.add_argument('--file', type=Path, default=None,
                   help='Analyze one AdversarialDF_n.csv instead of all attack files.')
    p.add_argument('--out-dir', type=Path, default=ROOT/'resultsRUL'/'anomaly_detection')
    return p

def prepare(args):
    attacks = [args.file] if args.file else paths(args.attack_dir, 'AdversarialDF_*.csv')
    if not attacks:
        raise ValueError('No adversarial CSV files found in {}'.format(args.attack_dir))
    clean = paths(args.clean_dir, 'NormalDF_*.csv')
    if not clean:
        raise ValueError('No clean CSV files found in {}'.format(args.clean_dir))
    clean_data = {p.name: load_csv(p) for p in clean}
    targets = []
    for attack in attacks:
        a = load_csv(attack)
        name = 'NormalDF_' + attack.stem.rsplit('_', 1)[1] + '.csv'
        if name not in clean_data:
            raise ValueError('Missing paired clean file: {}'.format(name))
        n = clean_data[name]
        if not np.array_equal(a[['unit','time']].values, n[['unit','time']].values):
            raise ValueError('Mismatched engine IDs/cycles: {}'.format(attack))
        targets.extend([(name, 'clean', n), (attack.name, 'fgsm', a)])
    if args.train_file:
        baseline = [load_train(args.train_file)]
        source = str(args.train_file.resolve())
    else:
        baseline = list(clean_data.values())
        source = str(args.clean_dir.resolve()) + ' (exploratory calibration)'
    return baseline, targets, source

def tol(*values):
    return RTOL * max([1.0] + [abs(float(v)) for v in values])

def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def save_cell_results(args, method, source, threshold_rows, thresholds_fields, targets, evaluate):
    out = args.out_dir / method
    write_csv(out/'thresholds.csv', ['calibration'] + thresholds_fields,
              [dict(r, calibration=source) for r in threshold_rows])
    details, summary, all_scores = [], [], []
    for filename, kind, df in targets:
        count = checked = 0
        for row in evaluate(df):
            checked += 1
            all_scores.append(dict(row, file=filename, dataset=kind))
            if row['flagged']:
                count += 1
                details.append(dict(row, file=filename, dataset=kind))
        summary.append(dict(file=filename, dataset=kind, checked=checked, flagged=count,
                            flag_rate=count/float(checked) if checked else '',
                            calibration=source))
    write_csv(out/'flags.csv', ['file','dataset','unit','cycle','sensor','value',
                              'statistic','lower','upper','flagged'], details)
    write_csv(out/'scores.csv', ['file','dataset','unit','cycle','sensor','value',
                                'statistic','lower','upper','flagged'], all_scores)
    write_csv(out/'summary.csv', ['file','dataset','checked','flagged','flag_rate',
                                'calibration'], summary)
    for kind in ['clean', 'fgsm']:
        rows = [r for r in summary if r['dataset']==kind]
        print('{}: {} flagged / {} checks'.format(kind, sum(r['flagged'] for r in rows),
                                                  sum(r['checked'] for r in rows)))
    print('Results: {}'.format(out))

def sensor_rows(df, sensor, stat, lower, upper, flags):
    for j, row in enumerate(df[['unit','time',sensor]].itertuples(index=False, name=None)):
        yield dict(unit=int(row[0]), cycle=int(row[1]), sensor=sensor, value=row[2],
                   statistic=stat[j], lower=lower, upper=upper, flagged=bool(flags[j]))

def transitions(df, sensor):
    for _, group in df.groupby('unit', sort=False):
        dt = np.diff(group['time'].values)
        if np.any(dt <= 0):
            raise ValueError('Nonpositive cycle difference')
        yield group.iloc[1:], np.abs(np.diff(group[sensor].values) / dt)

def engine_groups(frames):
    for df in frames:
        for _, group in df.groupby('unit', sort=False):
            yield group.reset_index(drop=True)

def split_calibration(frames, seed=42):
    """Disjoint engine-level fit/calibration split; never trains on attack data."""
    groups = list(engine_groups(frames))
    ids = sorted(set(int(g['unit'].iloc[0]) for g in groups))
    if len(ids) < 3:
        raise ValueError('At least 3 distinct clean engines needed for fit/calibration split')
    rng = np.random.RandomState(seed)
    rng.shuffle(ids)
    n_cal = max(1, int(np.ceil(len(ids)*0.25)))
    held = set(ids[:n_cal])
    return ([g for g in groups if int(g['unit'].iloc[0]) not in held],
            [g for g in groups if int(g['unit'].iloc[0]) in held])

def scaling(frames):
    x = np.concatenate([g[SENSORS].values for g in frames])
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd <= np.array([tol(v) for v in mu])] = 1.0
    return mu, sd

def quantile(values, q):
    v = np.asarray(values, dtype=float).reshape(-1)
    if not len(v) or not np.isfinite(v).all() or not 0 < q <= 1:
        raise ValueError('Invalid calibration scores or quantile')
    return float(np.percentile(v, 100*q))

def global_rows(df, scores, limit):
    for (unit, cycle), score in zip(df[['unit','time']].values, scores):
        yield dict(unit=int(unit),cycle=int(cycle),sensor='all',value=float(score),
                   statistic=float(score),lower=0.0,upper=limit,
                   flagged=bool(score>limit+tol(limit)))

def save_model_scores(args, method, source, targets, score_fn, threshold, extras=None):
    """Write one multivariate anomaly score per available cycle."""
    def evaluate(df):
        for rows, scores in score_fn(df):
            for row in global_rows(rows,scores,threshold):
                yield row
    info = dict(threshold=threshold, quantile=args.quantile)
    info.update(extras or {})
    save_cell_results(args,method,source,[info],list(info.keys()),targets,evaluate)
