from native_data import OUT,ROOT,csv,np
from collections import defaultdict
def load(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
d=defaultdict(dict)
for r in load('v5_ablation'):
    d[r['variant']][r['ID']]=r
for name,file in [('all_edges','v5_all_edges_trial'),('v5','v5_val')]:
    for r in load(file):
        if name=='all_edges': r['score']=r['closed_score']
        d[name][r['ID']]=r
assert len(d['v4'])==750 and all(set(v)==set(d['v4']) for v in d.values())
assert abs(np.mean([float(r['score']) for r in d['v4'].values()])-.9910654388851254)<1e-9
ids=['000384','000167','003197']
s=['# V5 validation and submission notes','','The leaderboard values supplied by the team are 0.97291 for V3 and 0.96386 for V4. V5 has no leaderboard measurement. The 500-image local holdout was kept closed.','','## Paired validation results','','All scores use the same 750 validation images. The three example IDs were inspected during development.','','| Variant | Score | Improved | Worse | 000384 | 000167 | 003197 |','|---|---:|---:|---:|---:|---:|---:|']
for n,rows in d.items():
    vals=np.array([float(rows[k]['score']) for k in d['v4']])
    if n=='v4': base=vals
    s.append(f'| {n} | {vals.mean():.7f} | {(vals>base+1e-10).sum()} | {(vals<base-1e-10).sum()} | '+ ' | '.join('%.6f'%float(rows[k]['score']) for k in ids)+' |')
s+=['','Raw skips both the neighbourhood filter and saturation recovery. No_fill keeps the filter. Fill variants change perimeter support percentages. Cut variants change the uint8 threshold. Guard requires a Phase value of 165 or GridNet support at 25 outside recovered areas. Small variants target predictions covering less than 1% of the image. Small_expand admits pixels with Phase at least 55 and GridNet at least 90. All_edges blocks recovery on any frame contact.','','## Case diagnostics','','| ID | Variant | FP | FN |','|---|---|---:|---:|']
for k in ids:
    for n in ['raw','no_fill','v4','v5']:
        r=d[n][k]
        s.append(f"| {k} | {n} | {r['fp']} | {r['fn']} |")
def preds(name):return {r['ID']:r['Predicted'] for r in load(name+'_submission')}
a,b,c,e=map(preds,['colour4000_t40_s90','context_v3_3','v4','v5'])
assert len(e)==500 and list(a)==list(b)==list(c)==list(e) and all(e.values())
def area(v):return np.fromstring(v,dtype=np.int64,sep=' ')[1::2].sum()
route=[k for k in a if a[k]!=b[k] and area(b[k])>=1.05*area(a[k])]
assert all(e[k]==b[k] for k in route)
num=sum(r['sparse']=='True' for r in d['v5'].values())
s+=['','## Selection and limitations','',f'V5 uses V3 when its sparse completion adds at least 5% area relative to V2. This selected {num} of 750 validation images and {len(route)} of 500 competition images. The other images use Phase at 105/255, blocking saturation recovery on components that meet at least two image edges. The sparse branch cannot be judged from the aggregate validation result. The corner rule was motivated by 000167 and may suppress genuine edits touching two sides.','',f'{sum(c[k]!=e[k] for k in e)} masks differ from V4. All 500 predictions passed dimension, RLE and ID checks.','', 'Run src/v5_ablation.py for paired ablations, src/cache_v5.py for Phase competition predictions, then src/v5.py val and src/v5.py export from this workspace with the existing V2 to V4 caches, context diagnostics and submissions.']
(ROOT/'error_analysis'/'reports'/'v5_results.md').write_text('\n'.join(s)+'\n',encoding='utf8')
print('\n'.join(s[9:25]+s[-5:-2]))
