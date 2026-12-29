"""Clean-calibrated statistical time-series anomaly detectors."""
import numpy as np
from common import parser, prepare, SENSORS, tol, scaling, quantile, engine_groups, sensor_rows, save_cell_results

def run(method):
    p=parser(method)
    p.add_argument('--quantile',type=float,default=0.999)
    p.add_argument('--window',type=int,default=10)
    p.add_argument('--alpha',type=float,default=0.2)
    p.add_argument('--k',type=float,default=0.5,help='CUSUM allowance in standardized units')
    p.add_argument('--process-ratio',type=float,default=0.05,help='Kalman Q/R ratio')
    args=p.parse_args()
    if not 0<args.quantile<=1 or args.window<2 or not 0<args.alpha<=1 or not args.k>=0 or not args.process_ratio>0:
        p.error('Invalid detector parameters')
    baseline,targets,source=prepare(args)
    mu,sd=scaling(baseline)
    # Estimate scalar measurement noise variance from consecutive clean first differences.
    # R=var(diff)/2 is a heuristic for independent measurement noise.
    clean_groups=list(engine_groups(baseline))
    differences=np.concatenate([np.diff(g[SENSORS].values,axis=0) for g in clean_groups if len(g)>1])
    r=np.maximum(np.var(differences,axis=0)/2, (np.array([tol(x) for x in mu]))**2)
    q=args.process_ratio*r

    def scores(group):
        v=group[SENSORS].values.astype(float)
        z=(v-mu)/sd
        n=len(group)
        if method=='moving_average':
            # Compare to preceding samples only (current reading excluded).
            if n<=args.window:
                return group.iloc[0:0],np.empty((0,len(SENSORS)))
            c=np.vstack([np.zeros((1,v.shape[1])),np.cumsum(v,axis=0)])
            past=(c[args.window:n]-c[:n-args.window])/args.window
            return group.iloc[args.window:],np.abs(v[args.window:]-past)
        if method=='ewma':
            state=np.zeros(v.shape[1]); a=np.empty_like(z)
            for t in range(n):
                state=args.alpha*z[t]+(1-args.alpha)*state
                a[t]=np.abs(state)
            return group,a
        if method=='cusum':
            pos=np.zeros(v.shape[1]); neg=pos.copy(); a=np.empty_like(z)
            for t in range(n):
                pos=np.maximum(0,pos+z[t]-args.k)
                neg=np.maximum(0,neg-z[t]-args.k)
                a[t]=np.maximum(pos,neg)
            return group,a
        if method=='kalman':
            state=v[0].copy(); cov=r.copy(); a=[]
            for t in range(1,n):
                dt=float(group['time'].iloc[t]-group['time'].iloc[t-1])
                pred_cov=cov+q*dt
                innovation=v[t]-state
                innovation_var=pred_cov+r
                a.append(np.abs(innovation)/np.sqrt(innovation_var))
                gain=pred_cov/innovation_var
                state=state+gain*innovation
                cov=(1-gain)*pred_cov
            return group.iloc[1:],np.asarray(a).reshape(-1,len(SENSORS))
        raise ValueError(method)

    # Stateful charts use an identical 80-cycle reset horizon during calibration
    # and evaluation for comparability with the exported FGSM windows.
    def chunks(g):
        if method in ('ewma','cusum'):
            for start in range(0,len(g),80):
                yield g.iloc[start:start+80].reset_index(drop=True)
        else:
            yield g
    cal=[scores(w)[1] for g in clean_groups for w in chunks(g)]
    cal=np.vstack(cal)
    if not len(cal):
        raise ValueError('No calibration scores; adjust moving window')
    limits=[quantile(cal[:,k],args.quantile) for k in range(len(SENSORS))]
    def evaluate(df):
        for g in engine_groups([df]):
            for w in chunks(g):
                rows,stat=scores(w)
                for k,s in enumerate(SENSORS):
                    limit=limits[k]
                    delta=stat[:,k]
                    epsilon=tol(limit,mu[k]) if method=='moving_average' else tol(limit)
                    for row in sensor_rows(rows,s,delta,0.0,limit,delta>limit+epsilon):
                        yield row
    fields=['sensor','quantile','threshold','mean','std','window','alpha','k','Q','R']
    th=[dict(sensor=s,quantile=args.quantile,threshold=limits[i],mean=mu[i],std=sd[i],
             window=args.window,alpha=args.alpha,k=args.k,Q=q[i],R=r[i]) for i,s in enumerate(SENSORS)]
    save_cell_results(args,method,source,th,fields,targets,evaluate)
