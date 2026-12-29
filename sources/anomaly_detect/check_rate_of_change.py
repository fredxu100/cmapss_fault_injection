"""Flag unusually large absolute cycle-to-cycle changes within each engine."""
import numpy as np
from common import parser, prepare, SENSORS, tol, transitions, sensor_rows, save_cell_results

def main():
    p = parser('rate of change')
    p.add_argument('--quantile', type=float, default=0.999)
    args = p.parse_args()
    if not 0 < args.quantile <= 1:
        p.error('--quantile must be in (0, 1]')
    baseline, targets, source = prepare(args)
    limits = {}
    for s in SENSORS:
        values = np.concatenate([v for df in baseline for _, v in transitions(df, s)])
        if not len(values):
            raise ValueError('No clean transitions for {}'.format(s))
        limits[s] = float(np.percentile(values, args.quantile*100))
    def evaluate(df):
        for s, hi in limits.items():
            for rows, delta in transitions(df, s):
                # Numerical tolerance also accounts for rounding of raw readings.
                t = tol(hi, df[s].abs().max())
                for row in sensor_rows(rows, s, delta, 0.0, hi, delta > hi+t):
                    yield row
    thresholds = [dict(sensor=s, quantile=args.quantile, max_abs_change_per_cycle=hi)
                  for s, hi in limits.items()]
    save_cell_results(args, 'rate_of_change', source, thresholds,
                      ['sensor','quantile','max_abs_change_per_cycle'], targets, evaluate)

if __name__ == '__main__':
    main()
