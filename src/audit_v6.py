from native_data import *
import hashlib
def load(name):
 with (OUT/name).open() as f:
  z=csv.DictReader(f); assert z.fieldnames==['ID','Predicted']
  return list(z)
a,b=load('v5_submission.csv'),load('v6_final_submission.csv')
arc=Archive(True)
assert len(a)==len(b)==len(arc.rows)==500
changes=[]
for k,u,v in zip(arc.rows,a,b):
 assert k==u['ID']==v['ID']
 if u!=v:
  shape=(int(arc.rows[k]['height']),int(arc.rows[k]['width']))
  p,q=[decode(r['Predicted'],*shape) for r in [u,v]]
  assert np.all(q>=p)
  changes.append((k,int(p.sum()),int(q.sum())))
s=np.load(CACHE/'v6_scores.npy')
assert (s[:,1,2]>=s[:,0,2]).all()
print(changes)
print([(k,r[0,2],r[1,2]) for k,r in zip(split_ids('val'),s) if r[0,2]!=r[1,2]])
doc=['# V6 final candidate','','The V5 Kaggle result of 0.97677 was supplied by the team. V6 has no leaderboard measurement. The local holdout was not reused.','','## Validation on 750 original images','','| Method | Mean IoU | Mean recall | Score | Improved vs V5 | Worse |','|---|---:|---:|---:|---:|---:|']
for j,l in enumerate(['V5','V6 enclosed recovery','Wide 125','Wide 160','Wide 200']):
 i,r,z=s[:,j].mean(0);d=s[:,j,2]-s[:,0,2]
 doc.append(f'| {l} | {i:.7f} | {r:.7f} | {z:.7f} | {(d>0).sum()} | {(d<0).sum()} |')
doc+=['','## Decision','','Use V5 and fill enclosed gaps only when evidence density is below 45%, total gap area is between 0.1% and 80% of predicted area, and over 85% of gap pixels are clipped or have RGB channel range at most 3. Connectivity is measured on a fourfold reduced grid. Nearly grey objects and genuine gaps can be confused. Thresholds were chosen during validation, so the tiny gain is descriptive. No ID-specific edits.','','The wide model helped simulated degradation but gave worse average results on the original images and was excluded. The stress baseline used only context predictions plus hole recovery, not the full V5 model.','','## Competition predictions changed','','| ID | V5 pixels | V6 pixels |','|---|---:|---:|']
doc += [f'| {k} | {i} | {j} |' for k,i,j in changes]
doc+=['','All 500 images passed shape and RLE checks. With equal scoring across all 500 images, changing five can improve the mean by at most 0.01. The leaderboard subset may differ.','','Reproduce from the project root with the V5 submission, archive and evidence caches using python src/final_v6.py 1. The chosen rule requires no new neural weights.','',hashlib.sha256((OUT/'v6_final_submission.csv').read_bytes()).hexdigest()]
(ROOT/'error_analysis'/'reports'/'v6_results.md').write_text('\n'.join(doc),encoding='utf8')
