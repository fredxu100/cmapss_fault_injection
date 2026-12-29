"""Flag absolute z-scores above a configurable cutoff using clean statistics."""
import numpy as np
import pandas as pd
from common import parser, prepare, SENSORS, tol, sensor_rows, save_cell_results

def main():
    p = parser('z-score')
    p.add_argument('--z', type=float, default=3.0)
    args = p.parse_args()
    if not np.isfinite(args.z) or args.z <= 0:
        p.error('--z must be finite and positive')
    baseline, targets, source = prepare(args)
    clean = pd.concat(baseline, ignore_index=True)
    stats = {s: (float(clean[s].mean()), float(clean[s].std(ddof=0))) for s in SENSORS}
    def evaluate(df):
        for s, (mu, sd) in stats.items():
            v = df[s].values
            if sd <= tol(mu):
                # z is undefined for a constant reference sensor; any real change is flagged.
                flags = np.abs(v-mu) > tol(mu)
                z = np.where(flags, np.inf, 0.0)
            else:
                z = np.abs(v-mu) / sd
                flags = z > args.z
            for row in sensor_rows(df, s, z, 0.0, args.z, flags):
                yield row
    thresholds = [dict(sensor=s, mean=mu, std=sd, z_limit=args.z, constant=sd<=tol(mu))
                  for s,(mu,sd) in stats.items()]
    save_cell_results(args, 'zscore', source, thresholds,
                      ['sensor','mean','std','z_limit','constant'], targets, evaluate)

if __name__ == '__main__':
    main()
