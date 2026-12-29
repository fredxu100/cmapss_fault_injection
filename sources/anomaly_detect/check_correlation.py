"""Window-level Pearson correlation change detector calibrated on clean windows."""
import numpy as np
from common import parser, prepare, SENSORS, tol, write_csv

def windows(df, length):
    # Non-overlapping windows aligned to the end of each clean training trajectory.
    for _, g in df.groupby('unit', sort=False):
        for start in range(len(g)%length, len(g)-length+1, length):
            yield g.iloc[start:start+length]

def matrix(df):
    v = df[SENSORS].values.astype(float)
    # Treat effectively constant channels as undefined, not zero correlation.
    valid = np.std(v, axis=0) > np.array([tol(x) for x in np.mean(v, axis=0)])
    out = np.full((len(SENSORS),len(SENSORS)), np.nan)
    if valid.sum() >= 2:
        out[np.ix_(valid,valid)] = np.corrcoef(v[:,valid], rowvar=False)
    return out

def main():
    p = parser('cross-sensor correlation')
    p.add_argument('--quantile', type=float, default=0.99)
    p.add_argument('--window', type=int, default=80)
    args = p.parse_args()
    if not 0 < args.quantile <= 1 or args.window < 3:
        p.error('quantile must be in (0,1], window must be >=3')
    baseline, targets, source = prepare(args)
    mats = np.array([matrix(w) for df in baseline for w in windows(df,args.window)])
    if len(mats) < 3:
        raise ValueError('Need at least three complete clean calibration windows')
    i,j = np.triu_indices(len(SENSORS),1)
    # Fixed pair set across all calibration windows for comparable scores.
    keep = np.isfinite(mats[:,i,j]).all(axis=0)
    i,j = i[keep],j[keep]
    if not len(i):
        raise ValueError('No sensor pairs vary in every calibration window')
    correlations = mats[:,i,j]
    expected = np.median(correlations, axis=0)
    scores = np.mean(np.abs(correlations-expected), axis=1)
    threshold = float(np.percentile(scores,args.quantile*100))
    out = args.out_dir/'correlation'
    write_csv(out/'thresholds.csv', ['calibration','window','quantile','windows','pairs','threshold'],
              [dict(calibration=source,window=args.window,quantile=args.quantile,
                    windows=len(mats),pairs=len(i),threshold=threshold)])
    write_csv(out/'reference_pairs.csv', ['sensor_a','sensor_b','median_clean_r'],
              [dict(sensor_a=SENSORS[a],sensor_b=SENSORS[b],median_clean_r=r)
               for a,b,r in zip(i,j,expected)])
    summaries, details = [], []
    for filename, kind, df in targets:
        for window in windows(df,args.window):
            observed = matrix(window)[i,j]
            deltas = np.abs(observed-expected)
            valid = np.isfinite(deltas)
            score = float(np.mean(deltas)) if valid.all() else np.nan
            summary = dict(file=filename,dataset=kind,unit=int(window['unit'].iloc[0]),
                           start_cycle=int(window['time'].iloc[0]),end_cycle=int(window['time'].iloc[-1]),
                           score=score,threshold=threshold,valid_pairs=int(valid.sum()),
                           status=('unscorable' if not valid.all() else
                                   'flagged' if score>threshold+tol(threshold) else 'normal'))
            summary['checked'] = int(summary['status'] != 'unscorable')
            summary['flagged'] = int(summary['status'] == 'flagged')
            summary['flag_rate'] = summary['flagged'] if summary['checked'] else ''
            summary['calibration'] = source
            summaries.append(summary)
            for a,b,ref,obs,d in zip(i,j,expected,observed,deltas):
                details.append(dict(file=filename,dataset=kind,unit=summary['unit'],
                                    start_cycle=summary['start_cycle'],end_cycle=summary['end_cycle'],
                                    sensor_a=SENSORS[a],sensor_b=SENSORS[b],reference_r=ref,
                                    observed_r=obs,abs_difference=d))
        if len(df)<args.window:
            raise ValueError('{} shorter than requested window'.format(filename))
    write_csv(out/'summary.csv', ['file','dataset','unit','start_cycle','end_cycle','score',
                                'threshold','valid_pairs','status','checked','flagged','flag_rate','calibration'], summaries)
    write_csv(out/'pair_details.csv', ['file','dataset','unit','start_cycle','end_cycle',
                                     'sensor_a','sensor_b','reference_r','observed_r','abs_difference'], details)
    for kind in ['clean','fgsm']:
        rows = [r for r in summaries if r['dataset']==kind]
        print('{}: {} flagged / {} windows ({} unscorable)'.format(kind,
              sum(r['status']=='flagged' for r in rows),len(rows),
              sum(r['status']=='unscorable' for r in rows)))
    print('Results: {}'.format(out))

if __name__ == '__main__':
    main()
