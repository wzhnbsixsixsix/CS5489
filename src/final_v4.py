"""CS5489 V4. Select once on validation, then use the same recipe on both unseen sets."""
import hashlib
from pathlib import Path
from v4_eval import (torch,np,CACHE,OUT,load,split_ids,load_grid,inputs,predict,
                     histogram,curves,fill,near,ThreadPoolExecutor,time,json,sys,
                     csv,Archive,encode,decode,saturation)
from phase_v4 import Phase
from native_data import ROOT
from jpeg_grid import evidence,valid_colours

LOCK=OUT/'v4_config.json'
VAL=OUT/'v4_validation.csv'
WEIGHTS=['detail_8200.pt','phase_6000.pt']
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def phase_model():
    m=Phase()
    m.load_state_dict(torch.load(OUT/WEIGHTS[1],map_location='cpu',weights_only=True))
    uv=m.uv.clone()
    m=m.eval().to('cuda',dtype=torch.float16,memory_format=torch.channels_last)
    m.uv=uv.cuda()
    return m

def phase_val():
    d=CACHE/'phase_val'
    d.mkdir(exist_ok=True)
    keys=[k for k in split_ids('val') if not (d/(k+'.npy')).exists()]
    m=phase_model()
    t=time.time()
    stats=[]
    for i,(k,x,y,rgb) in enumerate(inputs(keys,'val',m),1):
        p=predict(m,x,rgb=rgb)
        tmp=d/(k+'.tmp')
        with tmp.open('wb') as f: np.save(f,p)
        tmp.replace(d/(k+'.npy'))
        stats.append(histogram(p,y))
        if i%100==0 or i in (25,len(keys)):
            z=curves(np.array(stats)).mean(0)
            print('phase',i,round(time.time()-t,1),z[z[:,2].argmax()],flush=True)

def mix(p,q,w):
    if w==0: return p
    if w==1: return q
    return ((p.astype(np.uint16)+q+1)//2).astype(np.uint8)

def refine(prob,s,allowed):
    if allowed is not None: prob=np.where(allowed,prob,0)
    return fill(prob,s,90)

def validation_row(k):
    x,y=load_grid('val',k)
    p=np.load(CACHE/'detail_val'/(k+'.npy'))
    q=np.load(CACHE/'phase_val'/(k+'.npy'))
    s=np.unpackbits(np.load(CACHE/'sat'/(k+'.npy')),count=p.size).reshape(p.shape).view(bool)
    allowed=near(x,8)
    out=[]
    for w in [0,.5,1]:
        f=mix(p,q,w)
        out.append(histogram(refine(f,s,allowed),y))
    return out

def select():
    if (OUT/'v4_holdout.csv').exists():
        raise FileExistsError('Do not retune the frozen V4 after holdout evaluation')
    keys=split_ids('val')
    with ThreadPoolExecutor(3) as pool:
        a=np.stack(list(pool.map(validation_row,keys)))
    results=[]
    with VAL.open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['phase_weight','cut_uint8','miou','mrecall','score'])
        for j,w in enumerate([0,.5,1]):
            z=curves(a[:,j]).mean(0)
            for cut in range(70,141,5):
                wr.writerow([w,cut,*z[cut]])
                results.append(dict(phase_weight=w,cut=cut,miou=z[cut,0],mrecall=z[cut,1],score=z[cut,2]))
            print(max(results[-15:],key=lambda v:v['score']),flush=True)
    best=max(results,key=lambda v:v['score'])
    config=dict(**best,split='val',count=len(keys),near_size=8,support=90,
                weights={name:sha(OUT/name) for name in WEIGHTS},tta=False)
    LOCK.write_text(json.dumps(config,indent=2))
    print(config,flush=True)

def run(mode):
    assert mode in ['test','public']
    cfg=json.loads(LOCK.read_text())
    for name,digest in cfg['weights'].items():
        if sha(OUT/name)!=digest: raise ValueError('checkpoint mismatch')
    assert cfg['support']==90 and cfg['tta'] is False
    w=cfg['phase_weight']
    first=load() if w<1 else None
    second=phase_model() if w>0 else None
    public=mode=='public'
    a=Archive(public)
    if public:
        keys=list(a.rows)
        path=OUT/'v4_submission.csv'
    else:
        with (ROOT/'data_split'/'test_split.csv').open(encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        assert all(r['split']=='test' for r in rows)
        keys=[r['ID'] for r in rows]
        train,validation=set(split_ids("train")),set(split_ids("val"))
        assert len(train)==3750 and len(validation)==750 and not train & validation
        assert not set(keys).intersection(train | validation)
        assert set(keys) | train | validation == set(a.rows)
        path=OUT/'v4_holdout.csv'
        if path.exists(): raise FileExistsError('Holdout already evaluated')
    assert len(keys)==len(set(keys))==500
    valid_colours()
    def read(k):
        rgb,y=a.load(k)
        return rgb,y,evidence(rgb)
    t=time.time()
    scores=[]
    small=[]
    empty=0
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f, ThreadPoolExecutor(4) as pool:
        wr=csv.writer(f)
        wr.writerow(['ID','Predicted'] if public else ['ID','iou','recall','score'])
        jobs={}
        for i,k in enumerate(keys):
            while len(jobs)<8 and i+len(jobs)<len(keys):
                key=keys[i+len(jobs)]
                jobs[key]=pool.submit(read,key)
            rgb,y,x=jobs.pop(k).result()
            p=predict(first,x,rgb=rgb) if first is not None else None
            q=predict(second,x,rgb=rgb) if second is not None else None
            z=refine(mix(p,q,w),saturation(rgb),near(x,cfg['near_size']))
            mask=z>=cfg['cut']
            assert mask.shape==(int(a.rows[k]['height']),int(a.rows[k]['width']))
            rle=encode(mask)
            assert np.array_equal(mask,decode(rle,*mask.shape))
            empty+=int(not mask.any())
            if public:
                wr.writerow([k,rle])
            else:
                gt=np.count_nonzero(y)
                n=np.count_nonzero(mask)
                tp=np.count_nonzero(y&mask)
                iou=tp/(gt+n-tp) if gt else float(n==0)
                recall=tp/gt if gt else float(n==0)
                row=[iou,recall,.7*iou+.3*recall]
                scores.append(row)
                if gt<.01*y.size: small.append(row)
                wr.writerow([k,*row])
            if (i+1)%50==0: print(mode,i+1,round(time.time()-t,1),flush=True)
    tmp.replace(path)
    info=dict(mode=mode,count=len(keys),empty=empty,config_sha256=sha(LOCK),csv_sha256=sha(path))
    if public:
        with path.open(newline='') as f:
            reader=csv.DictReader(f)
            assert reader.fieldnames==['ID','Predicted']
            assert [r['ID'] for r in reader]==keys
    else:
        i,r,s=np.mean(scores,axis=0)
        info.update(miou=i,mrecall=r,score=s,small_count=len(small),small_score=np.mean(small,axis=0)[2])
    path.with_suffix('.json').write_text(json.dumps(info,indent=2))
    print(info,flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    for cmd in sys.argv[1:]:
        if cmd=='phase': phase_val()
        elif cmd=='select': select()
        else: run(cmd)
