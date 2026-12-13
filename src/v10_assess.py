"""Freeze the choice on 250 validation images. No public-derived weights in selection."""
from v9_assess import predict as old_predict, KEYS, OUT, CACHE, ROOT, np, csv, json, hashlib, sys

D=OUT/'v10'
V9=json.loads((OUT/'v9/config.json').read_text())['rule']
SIG=hashlib.sha256((D/'corrector.pt').read_bytes()).hexdigest()
BASE=('base',105,0)
def load(k,mode):
    with np.load(CACHE/('pred9_'+mode)/(k+'.npz')) as f, np.load(CACHE/('pred10_'+mode)/(k+'.npz')) as h:
        assert h['sig'].item()==SIG
        return f['data'],h['q'],f['gt'].view(bool),f['counts']

def masks(z,q,rules):
    b,d,ev,ph,_,flip,_,_=z.T
    b9=old_predict(z,V9)
    eligible=(d<=3)&(ev==0)&((ph>=105)==b)
    prev=(ph.astype(np.float32)+flip)*.5
    p=q[:,0].astype(np.float32)
    probs={'threshold':prev,'direct':p,'blend':(prev+p)/2,'phase':(ph+p)/2}
    if q.shape[1]>1:
        no=q[:,1].astype(np.float32)
        probs.update(no_aux=no,no_aux_blend=(prev+no)/2,no_aux_phase=(ph+no)/2)
    for method,cut,margin in rules:
        if method=='base':
            yield b9
        else:
            threshold=np.where(b9,cut-margin,cut+margin) if margin else cut
            yield np.where(eligible,probs[method]>=threshold,b9)

def score(k,rules):
    z,q,y,counts=load(k,'val')
    g,tp,n=map(int,counts)
    b=z[:,0].view(bool)
    n-=np.count_nonzero(b)
    tp-=np.count_nonzero(b&y)
    result=[]
    for m in masks(z,q,rules):
        s=tp+np.count_nonzero(m&y)
        a=n+np.count_nonzero(m)
        iou=s/(g+a-s) if g else float(a==0)
        rec=s/g if g else float(a==0)
        result.append([iou,rec,.7*iou+.3*rec,a-s,g-s])
    return result

def calibrate():
    rules=[BASE]+[(name,c,t) for name in ['threshold','direct','blend','phase'] for c in [90,98,105,112,120,128] for t in [0,15]]
    a=np.array([score(k,rules) for k in KEYS[:250]])
    d=a[:,:,2]-a[:,0:1,2]
    objective=d.mean(0)-.5*d.std(0)/np.sqrt(len(d))
    best=rules[objective.argmax()]
    with (D/'calibration.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['method','cut','margin','score','gain','objective'])
        for j,rule in enumerate(rules):
            w.writerow([*rule,a[:,j,2].mean(),d[:,j].mean(),objective[j]])
    cfg={'rule':best,'sig':SIG,'base':V9,'comparisons':{}}
    for name in ['threshold','direct','blend','phase']:
        j=max((j for j,r in enumerate(rules) if r[0]==name),key=lambda j:objective[j])
        cfg['comparisons'][name]=rules[j]
        print(rules[j],d[:,j].mean())
    (D/'config.json').write_text(json.dumps(cfg,indent=2))
    print('locked',best,flush=True)

def report():
    cfg=json.loads((D/'config.json').read_text())
    assert cfg['sig']==SIG and cfg['base']==V9
    rules={'V9':BASE,'V10':cfg['rule'],**cfg['comparisons']}
    for name,other in [('direct','no_aux'),('blend','no_aux_blend'),('phase','no_aux_phase')]:
        rules[other]=(other,*rules[name][1:])
    a=np.array([score(k,list(rules.values())) for k in KEYS])
    def read(path,col):
        with path.open() as f: vals={r['ID']:float(r[col]) for r in csv.DictReader(f)}
        return np.array([vals[k] for k in KEYS])
    assert np.allclose(read(OUT/'v9/paired.csv','V9'),a[:,0,2],rtol=0,atol=1e-9)
    areas=read(ROOT/'data_split/val_split.csv','area_ratio')
    wt=read(D/'local_weights.csv','weight')
    overall=read(D/'domain_weights.csv','weight')
    with (D/'paired.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['ID','partition',*rules,'gain','fp9','fn9','fp10','fn10','local_weight'])
        for i,k in enumerate(KEYS):
            w.writerow([k,'calibration' if i<250 else 'check',*a[i,:,2],a[i,1,2]-a[i,0,2],*a[i,0,3:],*a[i,1,3:],wt[i]])
    result={}
    for name,idx in [('all',slice(None)),('calibration',slice(250)),('check',slice(250,None)),('small',areas<.01),
                     ('public_like',wt.argsort()[-187:]),('sparse',np.array([(CACHE/'v8_val'/(k+'.npz')).exists() for k in KEYS]))]:
        v=a[idx]
        d=v[:,1,2]-v[:,0,2]
        ci=np.percentile(np.random.default_rng(99).choice(d,(5000,len(d))).mean(1),[2.5,97.5])
        result[name]=dict(n=len(v),scores=dict(zip(rules,v[:,:,2].mean(0))),miou=v[:,:2,0].mean(0).tolist(),
                          recall=v[:,:2,1].mean(0).tolist(),gain=d.mean(),ci=ci.tolist(),
                          wins=int((d>0).sum()),losses=int((d<0).sum()),
                          local_weighted=np.average(v[:,:2,2],axis=0,weights=wt[idx]).tolist(),
                          global_weighted=np.average(v[:,:2,2],axis=0,weights=overall[idx]).tolist())
        print(name,len(v),v[:,0,2].mean(),v[:,1,2].mean(),d.mean(),ci,flush=True)
    (D/'results.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    for cmd in sys.argv[1:]:{'calibrate':calibrate,'report':report}[cmd]()
