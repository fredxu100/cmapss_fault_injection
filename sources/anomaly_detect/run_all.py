"""Run all 11 detectors with shared input paths and default thresholds."""
import argparse
from pathlib import Path
import subprocess
import sys
import pandas as pd
from common import ROOT

METHODS=['range','rate_of_change','zscore','moving_average','ewma','cusum',
         'correlation','pca','kalman','autoencoder','lstm']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('attack-dir','clean-dir','train-file','file','out-dir','bounds-csv'):
        p.add_argument('--'+name,type=Path)
    args=p.parse_args()
    folder=Path(__file__).resolve().parent
    for method in METHODS:
        command=[sys.executable,str(folder/('check_'+method+'.py'))]
        for key,value in vars(args).items():
            if value is not None and (key!='bounds_csv' or method=='range'):
                command.extend(['--'+key.replace('_','-'),str(value)])
        print('\n=== {} ==='.format(method),flush=True)
        subprocess.check_call(command)
    out=args.out_dir or ROOT/'resultsRUL'/'anomaly_detection'
    rows=[]
    for method in METHODS+['physical_range']:
        df=pd.read_csv(str(out/method/'summary.csv'))
        for dataset,g in df.groupby('dataset'):
            files=g.groupby('file')[['checked','flagged']].sum()
            scored=files[files.checked>0]
            rows.append(dict(method=method,dataset=dataset,files=len(files),
                             scorable_files=len(scored),flagged_files=int((scored.flagged>0).sum()),
                             file_flag_rate=float((scored.flagged>0).mean()) if len(scored) else float('nan'),
                             checked=int(g.checked.sum()),flagged=int(g.flagged.sum())))
    pd.DataFrame(rows).to_csv(str(out/'comparison.csv'),index=False)
    print('Comparison: {}'.format(out/'comparison.csv'))

if __name__=='__main__':
    main()
