"""V9 evaluation. Pick a boundary rule on 250 validation images before reading check scores."""
from native_data import *
import json,hashlib,sys
D=OUT/'v9'
KEYS=split_ids('val',seed=907)
def choices():
    yield ('unchanged',0,0,0)
    for method in ['phase','texture','native','flip4','hard','average','phase_mix']:
        for radius in [1,3]:
            for cut in [75,90,105,120,135,150]:
                for margin in [0,30]:
                    yield (method,radius,cut,margin)

def predict(z,rule):
    name,r,cut,margin=rule
    b,d,x,phase,native,flip,hard,texture=z.T
    if name=='unchanged':return b.astype(bool)
    # Preserve V5-V8 interior corrections where Phase was deliberately overridden.
    eligible=(d<=r)&(x==0)&((phase>=105)==b)
    if name=='phase':p=phase
    elif name=='texture':p=texture
    elif name=='native':p=native
    elif name=='flip4':p=flip
    elif name=='hard':p=hard
    elif name=='average':p=(flip.astype(np.int16)+hard)/2
    elif name=='phase_mix':p=(flip.astype(np.int16)+phase)/2
    else:raise ValueError(rule)
    return np.where(eligible,p>=np.where(b!=0,cut-margin,cut+margin),b).astype(bool)

def score(k,rules):
    with np.load(CACHE/'pred9_val'/(k+'.npz')) as f:
        g,tp,n=map(int,f['counts'])
        z=f['data']; y=f['gt'].view(bool)
    b=z[:,0].view(bool)
    n-=np.count_nonzero(b);tp-=np.count_nonzero(b&y)
    result=[]
    for rule in rules:
        m=predict(z,rule)
        s=tp+np.count_nonzero(m&y);a=n+np.count_nonzero(m)
        iou=s/(g+a-s) if g else float(a==0)
        rec=s/g if g else float(a==0)
        result.append([iou,rec,.7*iou+.3*rec])
    return result

def calibrate():
    rs=list(choices())
    a=np.array([score(k,rs) for k in KEYS[:250]])
    delta=a[:,:,2]-a[:,0:1,2]
    # Keep selection robust to occasional large drops.
    objective=delta.mean(0)-.5*delta.std(0)/np.sqrt(len(delta))
    best=int(objective.argmax())
    with (D/'calibration.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['method','radius','cut','margin','mean_score','gain','objective'])
        for j,rule in enumerate(rs):w.writerow([*rule,a[:,j,2].mean(),delta[:,j].mean(),objective[j]])
    for name in dict.fromkeys(r[0] for r in rs):
        j=max((j for j,r in enumerate(rs) if r[0]==name),key=lambda j:objective[j])
        print(rs[j],a[:,j,2].mean(),delta[:,j].mean(),flush=True)
    cfg=dict(rule=rs[best],seed=907,n_calibration=250,n_check=500,weights={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in D.glob('*.pt')})
    print('chosen',cfg['rule'],flush=True)
    (D/'config.json').write_text(json.dumps(cfg,indent=2))

def report():
    rule=json.loads((D/'config.json').read_text())['rule']
    a=np.array([score(k,[('unchanged',0,0,0),rule]) for k in KEYS])
    with (OUT/'v7_final_validation.csv').open() as f: baseline={r['ID']:float(r['V7']) for r in csv.DictReader(f)}
    assert np.allclose(a[:,0,2],[baseline[k] for k in KEYS],atol=1e-9,rtol=0)
    with (ROOT/'data_split'/'val_split.csv').open() as f: areas={r['ID']:float(r['area_ratio']) for r in csv.DictReader(f)}
    small=np.array([areas[k]<.01 for k in KEYS])
    sparse=np.array([(CACHE/'v8_val'/(k+'.npz')).exists() for k in KEYS])
    with (D/'paired.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['ID','partition','V8','V9','gain','iou','recall'])
        for i,k in enumerate(KEYS):w.writerow([k,'calibration' if i<250 else 'check',*a[i,:,2],a[i,1,2]-a[i,0,2],*a[i,1,:2]])
    result={}
    for name,v in [('all',a),('calibration',a[:250]),('check',a[250:]),('small',a[small]),('sparse',a[sparse])]:
        d=v[:,1,2]-v[:,0,2]
        ci=np.percentile(np.random.default_rng(99).choice(d,(5000,len(d))).mean(1),[2.5,97.5])
        result[name]=dict(n=len(v),old=v[:,0,2].mean(),score=v[:,1,2].mean(),miou=v[:,1,0].mean(),mrecall=v[:,1,1].mean(),gain=d.mean(),ci=ci.tolist(),wins=int((d>0).sum()),losses=int((d<0).sum()))
        print(name,len(v),v[:,0,2].mean(),v[:,1,2].mean(),d.mean(),ci,flush=True)
    (D/'results.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    for cmd in sys.argv[1:]:{'calibrate':calibrate,'report':report}[cmd]()
