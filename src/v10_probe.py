"""Test simple generator hypotheses on two disjoint subsets of training images."""
from v10_domain import D, CACHE, np, auc
from scipy.fft import dctn
from scipy.ndimage import distance_transform_cdt
import json

a=np.load(CACHE/'train9.npy',mmap_mode='r')
fold=np.load(CACHE/'fold9.npy')
def blocks(z):
    return z.reshape(-1,12,8,12,8).transpose(0,1,3,2,4).reshape(-1,8,8)
def dct(index):
    rgb=a[index,:,:,:3].astype(np.float32)
    lum=np.rint(.299*rgb[...,0]+.587*rgb[...,1]+.114*rgb[...,2])
    c=dctn(blocks(lum-128),axes=(-2,-1),norm='ortho').reshape(-1,64)[:,1:]
    area=blocks(a[index,:,:,3]).sum((1,2))
    return c,area
fit=np.where(fold==1)[0][::4]
check=np.where(fold==2)[0][::4]
c,g=dct(fit)
c=c[g==0]
grid=np.arange(2,17)
def coherence(c):
    ok=np.abs(c)>2
    return np.stack([(np.cos(c*(2*np.pi/q))*ok).sum(0)/ok.sum(0).clip(1) for q in grid])
peaks=coherence(c)
q=grid[peaks.argmax(0)]
c,g=dct(check)
ok=(np.abs(c)>2)
use=((g==0)|(g==64))&(ok.sum(1)>=8)
scores=(np.cos(c*2*np.pi/q)*ok).sum(1)/ok.sum(1).clip(1)
out=dict(step_hypothesis=q.tolist(),blocks=int(use.sum()),dct_auc=auc(g[use]==64,-scores[use]),
         coherence_clean=scores[use&(g==0)].mean(),coherence_edit=scores[use&(g==64)].mean())
rgb=a[check,:,:,:3].astype(np.float32)
r,h,b=rgb.transpose(3,0,1,2)
u=np.rint(-.168736*r-.331264*h+.5*b)
v=np.rint(.5*r-.418688*h-.081312*b)
def residual(u):
    return np.abs(np.diff(u,n=3,axis=-1))
err=np.maximum(residual(u),residual(v))
gt=a[check,:,:,3]
ev=a[check,:,:,4]
for label,start in [('aligned',1),('shifted',0)]:
    for val in (0,1):
        z=(np.lib.stride_tricks.sliding_window_view(gt,4,axis=-1)==val).all(-1)
        key=label+('_clean' if not val else '_edit')
        out[key]=np.mean(err[...,start::2][z[...,start::2]]>3)
        z&=np.lib.stride_tricks.sliding_window_view(ev,4,axis=-1).max(-1)==0
        out[key+'_compatible']=np.mean(err[...,start::2][z[...,start::2]]>3)
dist=np.stack([distance_transform_cdt(y)-distance_transform_cdt(1-y) for y in gt if y.min()!=y.max()])
ev=ev[gt.min((1,2))!=gt.max((1,2))]
out['evidence_by_signed_distance']={str(i):ev[dist==i].mean() for i in [-3,-2,-1,1,2,3,4,5]}
# Stratify by JPEG evidence. Also compare blocks partially covered by GT.
ev_count=blocks(a[check,:,:,4]).sum((1,2))
def test(group,name):
    neg=group&(g==0)
    pos=group&(g>0)
    out[name]=dict(clean=int(neg.sum()),edited=int(pos.sum()),
                   auc=auc(pos[group],-scores[group]) if neg.any() and pos.any() else None)
test(use&(ev_count==0),'zero_evidence')
test((g<=8)&(ok.sum(1)>=8),'thin_edge')
test((g<=8)&(ok.sum(1)>=8)&(ev_count==0),'thin_edge_zero_evidence')
test(use&(ok.sum(1)<=16),'low_texture')
out['mixed_edge_total']=int(((g>0)&(g<64)).sum())
out['mixed_edge_no_evidence']=int(((g>0)&(g<64)&(ev_count==0)).sum())
(D/'fingerprint.json').write_text(json.dumps(out,indent=2))
print({k:v for k,v in out.items() if isinstance(v,dict)})
