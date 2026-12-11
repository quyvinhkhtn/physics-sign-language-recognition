"""NEW synthetic pilot, not original data or authentic signs; do not present as such."""
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import itertools

OUT=Path(__file__).resolve().parent
T=30; K=12; FREQ=1+0.25*np.arange(K)
GEN_SEED=20261009; STRESS_SEED=20261016

def generate():
    rng=np.random.default_rng(GEN_SEED)
    t=np.arange(T)/T
    X=[]; y=[]; ids=[]
    for s in range(15):
        offset=rng.normal(0,.025,4); scale=rng.uniform(.96,1.04,4)
        for k,f in enumerate(FREQ):
            a=2*np.pi*f*t
            base=np.column_stack([np.sin(a),np.cos(a),.75*np.sin(a+np.pi/4),.75*np.cos(a+np.pi/4)])
            for r in range(12):
                X.append(base*scale+offset+rng.normal(0,.025,(T,4)))
                y.append(k+1); ids.append(s)
    return np.array(X),np.array(y),np.array(ids)

def perturbations(X,seed):
    rng=np.random.default_rng(seed)
    n=len(X)
    return (rng.integers(-4,5,n),rng.uniform(.85,1.15,(n,1,4)),rng.normal(0,.06,(n,1,4)),rng.normal(0,.09,X.shape))

def apply(X,draws,flags):
    shift,scale,offset,noise=draws
    Z=X.copy()
    if flags[0]: Z=np.stack([np.roll(x,int(d),axis=0) for x,d in zip(Z,shift)])
    if flags[1]: Z=Z*scale
    if flags[2]: Z=Z+offset
    if flags[3]: Z=Z+noise
    return Z

def mixed(X,y,seed):
    rng=np.random.default_rng(seed)
    next_class=y%K+1
    pairs=np.array([rng.choice(np.flatnonzero(y==c)) for c in next_class])
    w=rng.uniform(.35,.65,(len(X),1,1))
    Z=(1-w)*X+w*X[pairs]
    Z=np.stack([np.roll(x,int(d),axis=0) for x,d in zip(Z,rng.integers(-6,7,len(X)))])
    return Z*rng.uniform(.8,1.2,(len(X),1,4))+rng.normal(0,.10,X.shape)

def main():
    X,y,ids=generate(); train=ids<10; test=~train
    model=RandomForestClassifier(n_estimators=120,max_depth=14,criterion='gini',random_state=GEN_SEED,n_jobs=-1)
    model.fit(X[train].reshape(-1,120),y[train]); Z=X[test]; yt=y[test]
    data=pd.DataFrame(X.reshape(-1,120),columns=[f't{t:02d}_c{c}' for t in range(T) for c in range(1,5)])
    data.insert(0,'split',np.where(train,'train','test')); data.insert(0,'synthetic_identity',ids); data.insert(0,'artificial_class',y); data.insert(0,'sample_id',np.arange(len(y)))
    data.to_csv(OUT/'synthetic_sequences.csv',index=False,float_format='%.9g')
    pd.DataFrame({'artificial_class':np.arange(1,K+1),'cycles_per_normalized_window':FREQ}).to_csv(OUT/'frequencies.csv',index=False)
    names=['shift','scale','offset','noise']; labels={ (0,0,0,0):'A: baseline',(1,0,0,0):'B1: shift only',(0,1,0,0):'B2: scale only',(0,0,1,0):'B3: offset only',(0,0,0,1):'B4: noise only',(1,1,1,1):'B: all four'}
    flags=sorted(itertools.product([0,1],repeat=4),key=lambda f:(sum(f),tuple(-x for x in f)))
    rows=[]; pred_rows=[]
    def record(name,values,seed,primary=False):
        pred=model.predict(values.reshape(-1,120)); p,r,f,_=precision_recall_fscore_support(yt,pred,labels=np.arange(1,13),average='macro',zero_division=0)
        rows.append(dict(condition=name,stress_seed=seed,n=len(yt),correct=int((pred==yt).sum()),accuracy=accuracy_score(yt,pred),macro_precision=p,macro_recall=r,macro_f1=f))
        if primary:
            pred_rows.extend(dict(condition=name,sample_id=i,true_class=a,predicted_class=b) for i,a,b in zip(np.flatnonzero(test),yt,pred))
        return pred
    for seed in range(STRESS_SEED,STRESS_SEED+10):
        draws=perturbations(Z,seed)
        for f in flags:
            name=labels.get(f,' + '.join(n for n,b in zip(names,f) if b))
            pred=record(name,apply(Z,draws,f),seed,seed==STRESS_SEED)
            if seed==STRESS_SEED and f==(0,0,0,0):
                pd.DataFrame(confusion_matrix(yt,pred,labels=np.arange(1,13)),index=np.arange(1,13),columns=np.arange(1,13)).to_csv(OUT/'baseline_confusion.csv',index_label='actual_class')
        record('C: mixed artificial classes',mixed(Z,yt,seed),seed,seed==STRESS_SEED)
    res=pd.DataFrame(rows); res.to_csv(OUT/'all_runs.csv',index=False)
    res[res.stress_seed==STRESS_SEED].to_csv(OUT/'primary_results.csv',index=False)
    res.groupby('condition',sort=False)[['accuracy','macro_precision','macro_recall','macro_f1']].agg(['mean','std']).to_csv(OUT/'stress_seed_summary.csv')
    pd.DataFrame(pred_rows).to_csv(OUT/'primary_predictions.csv',index=False)
    print('numpy',np.__version__,'pandas',pd.__version__,'sklearn',sklearn.__version__)
    print(res[res.stress_seed==STRESS_SEED].to_string(index=False))
    print(res.groupby('condition',sort=False).accuracy.agg(['mean','std']).to_string())
if __name__=='__main__': main()
