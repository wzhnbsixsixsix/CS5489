from native_data import *
from scipy.stats import rankdata
from scipy.optimize import minimize
from scipy.special import expit
D=OUT/'v10'
D.mkdir(exist_ok=True)
def auc(y,p):
    n=int(y.sum())
    return (rankdata(p)[y>0].sum()-n*(n+1)/2)/(n*(len(y)-n))
def classify(X,y,fold):
    pred=np.zeros(len(y)); models=[]
    for i in range(5):
        tr=fold!=i
        mu=X[tr].mean(0);sd=X[tr].std(0)+1e-6
        z=np.clip((X-mu)/sd,-5,5)
        z=np.column_stack([np.ones(len(z)),z,z**2])
        a=z[tr];t=y[tr]
        def loss(w):
            u=a@w
            return np.logaddexp(0,u).sum()-t@u+2*w@w,a.T@(expit(u)-t)+4*w
        w=minimize(loss,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B').x
        pred[~tr]=expit(z[~tr]@w)
        models.append((mu,sd,w))
    return pred,models

if __name__=='__main__':
    import json
    rng=np.random.default_rng(812)
    with open(ROOT/'error_analysis/reports/feature_analysis.csv') as f:
        rows=[r for r in csv.DictReader(f) if r['split'] in ['train','public','val']]
    cols='height width aspect_ratio mean_r mean_g mean_b std_y mean_hsv_sat clip_sat_ratio evidence_ratio hp_residual_mean fft_hf_ratio jpeg_blockiness chroma_y_lap_ratio'.split()
    X=np.array([[float(r[c]) for c in cols] for r in rows])
    tr=np.array([r['split']!='val' for r in rows])
    y=np.array([r['split']=='public' for r in rows])[tr].astype(float)
    fold=np.zeros(len(y),int)
    for v in [0,1]:
        idx=rng.permutation(np.flatnonzero(y==v)); fold[idx]=np.arange(len(idx))%5
    def run(z):
        pred,models=classify(z[tr],y,fold)
        ps=[]
        for mu,sd,w in models:
            a=np.clip((z[~tr]-mu)/sd,-5,5)
            ps.append(expit(np.column_stack([np.ones(len(a)),a,a**2])@w))
        q=np.mean(ps,0)
        w=np.clip(q/(1-q+1e-9)*7.5,.1,10)
        w/=w.mean()
        val=[r['ID'] for r in rows if r['split']=='val']
        return auc(y,pred),dict(zip(val,w))
    base,wt=run(X)
    with open(D/'domain_features.csv','w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['feature','train_mean','public_mean','univariate_auc','drop_in_auc_when_excluded'])
        a=[]
        for i,c in enumerate(cols):
            z=X[tr,i];u=auc(y,z)
            a.append([c,z[y==0].mean(),z[y==1].mean(),max(u,1-u),base-run(np.delete(X,i,1))[0]])
        wr.writerows(a)
    with open(D/'domain_weights.csv','w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['ID','weight']);wr.writerows(wt.items())
    print(base,750**2/np.sum(np.square(list(wt.values()))),sorted(a,key=lambda r:-r[-1])[:4])
    (D/'domain.json').write_text(json.dumps(dict(auc=base,effective_n=750**2/np.sum(np.square(list(wt.values())))),indent=2))
