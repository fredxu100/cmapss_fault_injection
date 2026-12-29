"""NumPy autoencoder and LSTM predictor for offline anomaly detection.

Both models learn solely from clean fit engines. A separate clean engine split
calibrates the residual threshold. No existing RUL model is modified.
"""
import numpy as np
from common import (parser,prepare,SENSORS,split_calibration,scaling,engine_groups,
                    quantile,save_model_scores)

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))

def init_ae(d,h,rng):
    return {'W1':rng.normal(0,1/np.sqrt(d),(d,h)), 'b1':np.zeros(h),
            'W2':rng.normal(0,1/np.sqrt(h),(h,d)), 'b2':np.zeros(d)}

def ae(p,x,y=None):
    h=np.tanh(x.dot(p['W1'])+p['b1'])
    out=h.dot(p['W2'])+p['b2']
    if y is None:
        return out
    residual=out-y
    dy=2*residual/residual.size
    dh=dy.dot(p['W2'].T)*(1-h*h)
    grad={'W2':h.T.dot(dy),'b2':dy.sum(axis=0),
          'W1':x.T.dot(dh),'b1':dh.sum(axis=0)}
    return float(np.mean(residual**2)),grad

def init_lstm(d,h,rng):
    b=np.zeros(4*h); b[h:2*h]=1.0
    return {'W':rng.normal(0,1/np.sqrt(d+h),(d+h,4*h)), 'b':b,
            'Wy':rng.normal(0,1/np.sqrt(h),(h,d)),'by':np.zeros(d)}

def lstm(p,x,y=None):
    n,t,d=x.shape
    hsize=p['Wy'].shape[0]
    h=np.zeros((n,hsize)); c=h.copy(); cache=[]
    for step in range(t):
        cat=np.concatenate([x[:,step,:],h],axis=1)
        gates=cat.dot(p['W'])+p['b']
        i,f,o=[sigmoid(gates[:,k*hsize:(k+1)*hsize]) for k in range(3)]
        g=np.tanh(gates[:,3*hsize:])
        prev=c
        c=f*prev+i*g
        h=o*np.tanh(c)
        cache.append((cat,prev,i,f,o,g,c))
    out=h.dot(p['Wy'])+p['by']
    if y is None:
        return out
    residual=out-y
    dy=2*residual/residual.size
    grad={k:np.zeros_like(v) for k,v in p.items()}
    grad['Wy']=h.T.dot(dy);grad['by']=dy.sum(axis=0)
    dh=dy.dot(p['Wy'].T);dc=np.zeros_like(c)
    for cat,prev,i,f,o,g,c in reversed(cache):
        tc=np.tanh(c)
        do=dh*tc
        dc=dc+dh*o*(1-tc*tc)
        di=dc*g; dg=dc*i; df=dc*prev
        dz=np.concatenate([di*i*(1-i),df*f*(1-f),do*o*(1-o),dg*(1-g*g)],axis=1)
        grad['W']+=cat.T.dot(dz);grad['b']+=dz.sum(axis=0)
        dh=dz.dot(p['W'].T)[:,d:]
        dc=dc*f
    return float(np.mean(residual**2)),grad

def train(params,forward,x,y,args,rng):
    m={k:np.zeros_like(v) for k,v in params.items()}
    v={k:np.zeros_like(a) for k,a in params.items()}
    step=0
    for epoch in range(args.epochs):
        order=rng.permutation(len(x))
        total=0.0
        for start in range(0,len(order),args.batch_size):
            idx=order[start:start+args.batch_size]
            loss,grad=forward(params,x[idx],y[idx])
            if not np.isfinite(loss):
                raise RuntimeError('Nonfinite model training loss')
            norm=np.sqrt(sum(np.sum(g*g) for g in grad.values()))
            factor=min(1.,5./max(norm,1e-12))
            step+=1
            for k in params:
                g=grad[k]*factor
                m[k]=0.9*m[k]+0.1*g
                v[k]=0.999*v[k]+0.001*g*g
                params[k]-=args.learning_rate*(m[k]/(1-0.9**step))/(np.sqrt(v[k]/(1-0.999**step))+1e-8)
            total+=loss*len(idx)
        print('Epoch {}/{} loss {:.6f}'.format(epoch+1,args.epochs,total/len(x)))

def sequence(z,window):
    if len(z)<=window:
        return np.empty((0,window,z.shape[1])),z[:0]
    return np.stack([z[t-window:t] for t in range(window,len(z))]),z[window:]

def run(method):
    p=parser(method)
    p.add_argument('--quantile',type=float,default=0.99)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--learning-rate',type=float,default=0.003)
    p.add_argument('--hidden',type=int,default=8 if method=='autoencoder' else 16)
    p.add_argument('--window',type=int,default=10)
    p.add_argument('--max-samples',type=int,default=20000)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if not 0<args.quantile<=1 or min(args.epochs,args.batch_size,args.hidden,args.window,args.max_samples)<1 or not args.learning_rate>0:
        p.error('Invalid neural model parameters')
    baseline,targets,source=prepare(args)
    fit,cal=split_calibration(baseline,args.seed)
    mu,sd=scaling(fit)
    d=len(SENSORS)
    rng=np.random.RandomState(args.seed)
    if method=='autoencoder':
        if args.hidden>=d:
            p.error('Autoencoder bottleneck must be smaller than number of sensors')
        params=init_ae(d,args.hidden,rng)
        forward=ae
        x=np.concatenate([(g[SENSORS].values-mu)/sd for g in fit])
        y=x.copy()
    else:
        params=init_lstm(d,args.hidden,rng)
        forward=lstm
        data=[sequence((g[SENSORS].values-mu)/sd,args.window) for g in fit]
        x=np.concatenate([item[0] for item in data])
        y=np.concatenate([item[1] for item in data])
    if not len(x):
        raise ValueError('No clean training examples available')
    if len(x)>args.max_samples:
        take=rng.choice(len(x),args.max_samples,replace=False)
        x,y=x[take],y[take]
    train(params,forward,x,y,args,rng)
    def score_fn(df):
        for g in engine_groups([df]):
            z=(g[SENSORS].values-mu)/sd
            if method=='autoencoder':
                x,y= z,z
                rows=g
            else:
                x,y=sequence(z,args.window)
                rows=g.iloc[args.window:]
            if not len(x):
                continue
            pred=forward(params,x)
            yield rows,np.mean((pred-y)**2,axis=1)
    c=[s for g in cal for _,s in score_fn(g)]
    if not c:
        raise ValueError('No clean calibration residuals')
    threshold=quantile(np.concatenate(c),args.quantile)
    save_model_scores(args,method,source,targets,score_fn,threshold,
                      dict(epochs=args.epochs,hidden=args.hidden,window=args.window,
                           fit_engines=len(fit),calibration_engines=len(cal),training_samples=len(x),seed=args.seed))
    path=args.out_dir/method/'model.npz'
    np.savez(str(path),mean=mu,std=sd,window=args.window,**params)
