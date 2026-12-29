"""Principal component reconstruction error, fitted on clean engines only."""
import numpy as np
from common import parser, prepare, scaling, split_calibration, SENSORS, engine_groups, quantile, save_model_scores

def main():
    p=parser('PCA')
    p.add_argument('--quantile',type=float,default=0.99)
    p.add_argument('--variance',type=float,default=0.95)
    args=p.parse_args()
    if not 0<args.variance<=1:
        p.error('--variance must be in (0,1]')
    baseline,targets,source=prepare(args)
    fit,cal=split_calibration(baseline)
    mu,sd=scaling(fit)
    x=np.concatenate([(g[SENSORS].values-mu)/sd for g in fit])
    _,sing,vt=np.linalg.svd(x,full_matrices=False)
    var=sing**2
    if var.sum()==0:
        raise ValueError('No clean variance for PCA')
    num=min(len(SENSORS)-1,int(np.searchsorted(np.cumsum(var)/var.sum(),args.variance)+1))
    components=vt[:num]
    def score_fn(df):
        for g in engine_groups([df]):
            z=(g[SENSORS].values-mu)/sd
            error=z-z.dot(components.T).dot(components)
            yield g,np.mean(error**2,axis=1)
    threshold=quantile(np.concatenate([s for g in cal for _,s in score_fn(g)]),args.quantile)
    save_model_scores(args,'pca',source,targets,score_fn,threshold,
                      dict(components=num,retained_variance=float(var[:num].sum()/var.sum())))
    path=args.out_dir/'pca'/'model.npz'
    np.savez(str(path),mean=mu,std=sd,components=components)

if __name__=='__main__':
    main()
