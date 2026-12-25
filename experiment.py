"""Mini molecular JEPA-style masked fingerprint representation study.
No medical efficacy or molecular design claims. See README for scope."""
from __future__ import annotations
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse, hashlib, json, math, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, Crippen, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

DATA_SHA='8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189'
D,H,Z=512,96,24
SEEDS=[13,29,47,71,89]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def data(p):
    if sha(p)!=DATA_SHA: raise ValueError("Unexpected dataset hash; stop before training.")
    tab=pd.read_csv(p)
    rows={}
    for _,r in tab.iterrows():
        m=Chem.MolFromSmiles(r["smiles"].strip())
        if m is None: raise ValueError("Invalid SMILES")
        canonical=Chem.MolToSmiles(m, isomericSmiles=True)
        rows.setdefault(canonical,[]).append(float(r["measured log solubility in mols per litre"]))
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=D)
    rec=[]
    for s, ys in sorted(rows.items()):
        m=Chem.MolFromSmiles(s)
        scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=m,includeChirality=False)
        f=np.array(gen.GetCountFingerprintAsNumPy(m),dtype=np.float32)
        ds=[Descriptors.MolWt(m),Crippen.MolLogP(m),rdMolDescriptors.CalcTPSA(m),rdMolDescriptors.CalcNumHBD(m),rdMolDescriptors.CalcNumHBA(m),rdMolDescriptors.CalcNumRotatableBonds(m),rdMolDescriptors.CalcNumAromaticRings(m),rdMolDescriptors.CalcFractionCSP3(m),sum(a.GetIsAromatic() for a in m.GetAtoms())/m.GetNumHeavyAtoms(),m.GetNumHeavyAtoms()]
        rec.append((s,scaffold,np.mean(ys),np.log1p(f),ds,len(ys)))
    return ([r[0] for r in rec],[r[1] for r in rec],np.array([r[2] for r in rec]),np.array([r[3] for r in rec]),np.array([r[4] for r in rec]),len(tab),[r[5] for r in rec])
def split(scaffolds):
    # Deterministic scaffold group split; all acyclic molecules share an empty scaffold.
    groups={}
    for i,s in enumerate(scaffolds): groups.setdefault(s,[]).append(i)
    ordered=sorted(groups.values(),key=lambda g:(-len(g),g[0]))
    n=len(scaffolds); a,b,c=[],[],[]
    for g in ordered:
        if len(a)+len(g)<=int(.8*n): a+=g
        elif len(b)+len(g)<=int(.1*n): b+=g
        else: c+=g
    sets=[set(scaffolds[i] for i in l) for l in (a,b,c)]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    assert len(set(a+b+c))==n
    return tuple(np.array(sorted(l)) for l in (a,b,c))
def init(seed):
    r=np.random.default_rng(seed)
    return [r.normal(0,1/np.sqrt(D),(D,H)).astype(np.float32),np.zeros(H,dtype=np.float32),
            r.normal(0,1/np.sqrt(H),(H,Z)).astype(np.float32),np.zeros(Z,dtype=np.float32)]
def forward(x,p):
    h=np.tanh(x@p[0]+p[1]); z=h@p[2]+p[3]
    return h,z
def backward(x,h,g,p):
    dh=(g@p[2].T)*(1-h*h)
    return [x.T@dh,dh.sum(0),h.T@g,g.sum(0)]
class Adam:
    def __init__(self,p,lr=.002):
        self.m=[np.zeros_like(a) for a in p];self.v=[np.zeros_like(a) for a in p];self.t=0;self.lr=lr
    def step(self,p,g):
        self.t+=1
        for i,(a,b) in enumerate(zip(p,g)):
            self.m[i]=.9*self.m[i]+.1*b; self.v[i]=.999*self.v[i]+.001*b*b
            a-=self.lr*(self.m[i]/(1-.9**self.t))/(np.sqrt(self.v[i]/(1-.999**self.t))+1e-8)
def effective_rank(z):
    sv=np.linalg.svd(z-z.mean(0),compute_uv=False); p=sv**2/(np.sum(sv**2)+1e-20)
    return float(np.exp(-np.sum(p*np.log(np.maximum(p,1e-20)))))
def pretrain(x,seed,epochs):
    # Disjoint random bit views. Predictor learns target latent, not raw fingerprint.
    r=np.random.default_rng(seed+1000); p=init(seed); q=[v.copy() for v in p]
    pred=[np.eye(Z,dtype=np.float32),np.zeros(Z,dtype=np.float32)]
    opt=Adam(p+pred, .002)
    history=[]
    for ep in range(epochs):
        losses=[]
        order=r.permutation(len(x))
        for idx in np.array_split(order, math.ceil(len(order)/64)):
            keep=r.random((len(idx),D))>.4
            xc=x[idx]*keep; xt=x[idx]*(~keep)
            h,z=forward(xc,p); _,t=forward(xt,q)
            yp=z@pred[0]+pred[1]; err=yp-t
            g=2*err/err.size
            center=z-z.mean(0); sd=np.sqrt(np.mean(center*center,0)+1e-4)
            hinge=np.maximum(.35-sd,0)
            gv=-center*(sd<.35)/(len(z)*Z*sd)
            gz=g@pred[0].T+gv
            grad=backward(xc,h,gz,p)+[z.T@g,g.sum(0)]
            opt.step(p+pred,grad)
            for qa,pa in zip(q,p): qa[:]=.99*qa+.01*pa
            losses.append((float(np.mean(err*err)),float(np.mean(hinge))))
        if ep in (0,epochs-1) or (ep+1)%20==0:
            zfull=forward(x,p)[1]
            history.append(dict(epoch=ep+1,latent_mse=float(np.mean([l[0] for l in losses])),variance_hinge=float(np.mean([l[1] for l in losses])),embedding_mean_std=float(zfull.std(0).mean()),effective_rank=effective_rank(zfull)))
    return p,history
def supervise(x,y,seed,epochs):
    r=np.random.default_rng(seed+2000); p=init(seed)
    head=[r.normal(0,1/np.sqrt(Z),(Z,1)).astype(np.float32),np.zeros(1,dtype=np.float32)]
    mu,sig=float(y.mean()),float(y.std()); yn=(y-mu)/sig; opt=Adam(p+head, .002)
    for ep in range(epochs):
        for idx in np.array_split(r.permutation(len(x)),math.ceil(len(x)/64)):
            h,z=forward(x[idx],p)
            e=z@head[0]+head[1]-yn[idx,None]; g=(2*e/len(idx)).astype(np.float32)
            opt.step(p+head,backward(x[idx],h,g@head[0].T,p)+[z.T@g,g.sum(0)])
    return lambda xx: ((forward(xx,p)[1]@head[0]+head[1]).ravel()*sig+mu)
def score(y,yp):
    e=yp-y
    return dict(rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(np.abs(e))),r2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)))
def conformal(ycal,pcal,ytest,ptest,alpha=.1):
    e=np.abs(ycal-pcal); k=min(len(e),math.ceil((len(e)+1)*(1-alpha)))
    width=float(np.sort(e)[k-1])
    return dict(coverage=float(np.mean(np.abs(ytest-ptest)<=width)),interval_width=2*width,half_width=width)
def main():
    a=argparse.ArgumentParser(); a.add_argument("--data",default="data/delaney-processed.csv");a.add_argument("--out",default="results");a.add_argument("--pretrain-epochs",type=int,default=100);a.add_argument("--supervised-epochs",type=int,default=120);args=a.parse_args()
    tic=time.perf_counter(); out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    smi,sc,y,x,desc,raw_n,dup=data(args.data); train,cal,test=split(sc)
    xx=np.concatenate([x,desc],1)
    splitlabels=np.full(len(y),"",dtype=object)
    for tag,ids in zip(["train","calibration","test"],(train,cal,test)): splitlabels[ids]=tag
    pd.DataFrame(dict(smiles=smi,scaffold=sc,split=splitlabels,raw_rows=dup)).to_csv(out/"splits.csv",index=False)
    runs=[]; preds={}; histories={}
    print("Splits",len(train),len(cal),len(test),flush=True)
    for seed in SEEDS:
        start=time.perf_counter(); p,hist=pretrain(x[train],seed,args.pretrain_epochs); pt=time.perf_counter()-start
        initp=init(seed); histories[str(seed)]=hist
        print("Pretrain",seed,round(pt,2),hist[-1],flush=True)
        z=forward(x,p)[1]; z0=forward(x,initp)[1]
        rng=np.random.default_rng(seed); shuffled=rng.permutation(train)
        for frac in [.25,1.0]:
            sub=shuffled[:round(len(train)*frac)]; print("Labels",seed,frac,len(sub),flush=True)
            methods={}
            methods["JEPA frozen + ridge"]=(lambda z=z: (lambda model: model.predict(z))(make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(z[sub],y[sub])))
            methods["Random frozen + ridge"]=(lambda z0=z0: (lambda model: model.predict(z0))(make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(z0[sub],y[sub])))
            methods["Supervised same encoder"]=(lambda: supervise(x[sub],y[sub],seed,args.supervised_epochs)(x))
            methods["Fingerprint + descriptor RF"]=(lambda: RandomForestRegressor(n_estimators=200,min_samples_leaf=2,max_features=.5,random_state=seed,n_jobs=1).fit(xx[sub],y[sub]).predict(xx))
            methods["Descriptor ridge"]=(lambda: make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(desc[sub],y[sub]).predict(desc))
            for name,fn in methods.items():
                start=time.perf_counter(); yp=fn(); elapsed=time.perf_counter()-start
                assert np.all(np.isfinite(yp))
                runs.append(dict(seed=seed,label_fraction=frac,n_labels=len(sub),method=name,fit_predict_s=elapsed,pretrain_s=pt if name.startswith("JEPA") else 0,**score(y[test],yp[test])))
                preds[(frac,name,seed)]=yp
    means=[]
    for name in sorted({r["method"] for r in runs}):
        for frac in [.25,1.0]:
            rr=[r for r in runs if r["method"]==name and r["label_fraction"]==frac]
            ensemb=np.stack([preds[(frac,name,s)] for s in SEEDS]); yp=ensemb.mean(0)
            c=conformal(y[cal],yp[cal],y[test],yp[test]); error=np.abs(yp[test]-y[test]); spread=ensemb[:,test].std(0)
            # Exploratory rank correlation and risk among the 80% least variable cases.
            from scipy.stats import spearmanr
            rho=float(spearmanr(error,spread).statistic) if np.std(spread)>1e-10 else None
            if rho is not None and not np.isfinite(rho): rho=None
            keep=np.argsort(spread)[:math.ceil(.8*len(test))]
            means.append(dict(method=name,label_fraction=frac,mean_seed_rmse=float(np.mean([r['rmse'] for r in rr])),sd_seed_rmse=float(np.std([r['rmse'] for r in rr],ddof=1)),mean_seed_mae=float(np.mean([r['mae'] for r in rr])),mean_fit_predict_s=float(np.mean([r['fit_predict_s'] for r in rr])),mean_pretrain_s=float(np.mean([r['pretrain_s'] for r in rr])),ensemble_rmse=score(y[test],yp[test])['rmse'],**c,spread_error_spearman=rho,least_variable_80pct_rmse=score(y[test][keep],yp[test][keep])['rmse']))
    pd.DataFrame(runs).to_csv(out/"per_seed.csv",index=False);pd.DataFrame(means).to_csv(out/"summary.csv",index=False)
    p_rows=[]
    for (frac,name,seed), yp in preds.items():
        for idx in np.concatenate((cal,test)): p_rows.append(dict(row=int(idx),split=splitlabels[idx],seed=seed,label_fraction=frac,method=name,measured=float(y[idx]),predicted=float(yp[idx])))
    pd.DataFrame(p_rows).to_csv(out/"predictions.csv",index=False)
    report=dict(dataset=dict(sha256=sha(args.data),raw_n=raw_n,canonical_n=len(y),duplicate_rows=raw_n-len(y),split_sizes={tag:len(ids) for tag,ids in zip(["train","calibration","test"],(train,cal,test))},scaffold_counts={tag:len(set(sc[i] for i in ids)) for tag,ids in zip(["train","calibration","test"],(train,cal,test))}),protocol=dict(seeds=SEEDS,pretrain_epochs=args.pretrain_epochs,supervised_epochs=args.supervised_epochs,mask_fraction=.4,encoder_dims=[D,H,Z],encoder_parameters=sum(v.size for v in init(13)),source="DeepChem Delaney ESOL",held_out_scaffolds=True,label_fractions=[.25,1.0],pretraining_only_train_structures=True),environment=dict(python=platform.python_version(),rdkit=rdBase.rdkitVersion,numpy=np.__version__,sklearn=sklearn.__version__,machine=platform.machine(),cpu="CPU only / one BLAS thread"),wall_seconds=time.perf_counter()-tic,history=histories,summary=means)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    df=pd.DataFrame(means)
    print(df.to_string(index=False),flush=True)
if __name__=="__main__": main()
