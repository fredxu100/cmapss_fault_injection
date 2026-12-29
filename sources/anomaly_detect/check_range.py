"""Empirical thresholds and separately reported documented physical bounds."""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from common import parser, prepare, SENSORS, tol, sensor_rows, save_cell_results

def number(value):
    if pd.isna(value) or str(value).strip() in ('','—','-'):
        return None
    match = re.fullmatch(r'\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(?:\[\d+\]\s*)*', str(value))
    if not match:
        raise ValueError('Unsupported physical bound: {}'.format(value))
    return float(match.group(1))

def main():
    p = parser('range')
    p.add_argument('--bounds-csv', type=Path, default=Path(__file__).with_name('physical_bounds.csv'))
    args = p.parse_args()
    baseline, targets, source = prepare(args)
    clean = pd.concat(baseline, ignore_index=True)
    bounds = {s:(float(clean[s].min()),float(clean[s].max())) for s in SENSORS}
    def run(method,bounds,source):
        def evaluate(df):
            for s,(lo,hi) in bounds.items():
                if lo is None and hi is None:
                    continue
                v = df[s].values
                flags = np.zeros(len(v),dtype=bool)
                if lo is not None:
                    flags |= v < lo-tol(lo)
                if hi is not None:
                    flags |= v > hi+tol(hi)
                for row in sensor_rows(df,s,v,lo,hi,flags):
                    yield row
        thresholds=[dict(sensor=s,minimum=lo,maximum=hi,covered=lo is not None or hi is not None)
                    for s,(lo,hi) in bounds.items()]
        save_cell_results(args,method,source,thresholds,['sensor','minimum','maximum','covered'],targets,evaluate)
    run('range',bounds,source)
    spec=pd.read_csv(str(args.bounds_csv))
    ids=spec['sensor_id'].astype(str).str.lower()
    if ids.duplicated().any():
        raise ValueError('Duplicate physical sensor bounds')
    physical={s:(None,None) for s in SENSORS}
    for s,lo,hi in zip(ids,spec['physical_min'],spec['physical_max']):
        if s not in physical:
            raise ValueError('Unknown sensor {}'.format(s))
        lo,hi=number(lo),number(hi)
        if lo is not None and hi is not None and lo>hi:
            raise ValueError('Inverted physical bounds for {}'.format(s))
        physical[s]=(lo,hi)
    run('physical_range',physical,str(args.bounds_csv.resolve()))

if __name__=='__main__':
    main()
