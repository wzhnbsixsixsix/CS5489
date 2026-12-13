"""Build the standalone Canvas submission from the local V10 training run."""
from pathlib import Path
import ast, torch, nbformat as nb, json, csv, base64,zlib,sys
R=Path(__file__).resolve().parents[1]
A=R/'artifacts/native'
O=R/'sub_canvas'
O.mkdir(exist_ok=True)
def read(name):return (R/'src'/(name+'.py')).read_text(encoding='utf-8-sig')
def take(file,names):
    src=read(file)
    return '\n\n'.join('\n'.join(src.splitlines()[min([n.lineno]+[d.lineno for d in n.decorator_list])-1:n.end_lineno]) for n in ast.parse(src).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names.split())
def code(x):
    compile(x,'cell','exec')
    return nb.v4.new_code_cell(x.strip())
md=nb.v4.new_markdown_cell
def save(cells,name):
    book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':dict(name='python3',display_name='Python 3',language='python')})
    nb.validate(book)
    nb.write(book,O/name)
t=nb.read(next(R.glob('TestTemplate*')),4).cells
paths=dict(colour='colour_4000',ctx='context',phase='phase_6000',texture='texture7_6300',gate='v8/gate',ref='v10/corrector')
for j in range(1,6):
    paths['expert'+str(j)]=f'v8/fold{j}'
    paths['prior'+str(j)]=f'v9/texture_fold{j}'
def package(root,dest):
    bundle={k:torch.load(root/(v+'.pt'),weights_only=True,map_location='cpu') for k,v in paths.items()}
    torch.save(bundle,dest)
package(A,O/'model.pth')
setup=t[1].source.replace('path_to_test_images','test_images')+'''
from torch import nn
from functools import lru_cache
torch.set_num_threads(min(4,torch.get_num_threads()))
TILE,HALO,T,M=192,16,64,24
'''
arch='\n\n'.join([take('jpeg_grid','valid_colours evidence'),take('grid_model','GridNet ColourNet'),take('context_net','net'),take('detail_v4','Residual Detail'),take('phase_v4','Phase'),take('texture7','conv Texture'),take('v8_train','features Experts gate meta combine')])
ref=take('v10_train','Boundary')
ref=ref[:ref.index('        state=torch.load')]+'''        self.stem[0]=nn.Conv2d(56,32,3,padding=1)
        self.final[-1]=nn.Conv2d(32,3,1)

'''+ref[ref.index('    def forward'):]
arch+='\n\n'+ref
helpers='\n\n'.join([take('clip_fill','reduce4 support fill'),take('v5_support','enclosed'),take('adaptive_context','holes'),take('v4_eval','near saturation'),take('v8_cluster','additions'),take('v8_final','select'),take('final7','recover').replace('out=merge(b,p,d,4)','out=b|(p>=225) if d<.65 else b'),take('grid_predict','predict'),take('context_predict','predict').replace('def predict','def context').replace("mode='reflect'","mode='reflect' if min(h,w)>52 else 'replicate'"),take('texture7_infer','infer'),take('v8_infer','predict').replace('def predict','def experts_predict'),take('v10_infer','forward')])
helpers=helpers.replace("torch.autocast('cuda')","torch.autocast('cuda',enabled=device.type=='cuda')").replace("device='cuda'","device=device").replace(".to('cuda',",".to(device,").replace("dtype=torch.float16","dtype=torch.float16 if device.type=='cuda' else torch.float32")
runtime="""
def build_model():
    models=nn.ModuleDict(dict(colour=ColourNet(),ctx=net(),phase=Phase(),texture=Texture(),gate=gate(),ref=Boundary()))
    for j in range(1,6):
        models[f'expert{j}']=Experts()
        models[f'prior{j}']=Texture()
    return models

def load_model(model_path,device):
    model=build_model()
    states=torch.load(model_path,map_location='cpu',weights_only=True)
    assert set(states)==set(model)
    for name,module in model.items():
        module.load_state_dict(states[name],strict=True)
        module.to(device)
        if name!='gate':module.to(memory_format=torch.channels_last)
    if device.type=='cuda':
        uv=model['phase'].uv.clone()
        for key in ('phase','colour','ctx'):model[key].half()
        model['phase'].uv=uv
    return model.eval()

def coarse(model,rgb,x,phase):
    p=predict(model['colour'],x,rgb=rgb)
    sat=saturation(rgb)
    n=max(1,np.count_nonzero(p>=102))
    if np.count_nonzero(x)<.6*n:
        q=context(model['ctx'],x)
        q[x>0]=255
        if np.count_nonzero((q>=102)&(p<102))>.05*n:
            base=fill(p,sat,90)>=102
            m=base|(q>=95)
            hole=holes(m)
            m|=hole&(q>=10)
            if np.count_nonzero(hole)<.65*n: m|=hole
            if np.count_nonzero(m)>=1.05*np.count_nonzero(base):return m
    a=np.where(near(x,8),phase,0)
    z=enclosed(a,sat)
    m=a>=105
    if z is not None and z.max()>=90:
        m|=sat&(z>=90).repeat(4,0).repeat(4,1)[:m.shape[0],:m.shape[1]]
    return m

@torch.inference_mode()
def predict_binary_mask(model,image,device):
    rgb=np.asarray(image.convert('RGB'))
    x=evidence(rgb)
    h,w=x.shape
    if not x.any():return np.zeros_like(x)
    phase=predict(model['phase'],x,rgb=rgb)
    b=coarse(model,rgb,x,phase)
    density=np.count_nonzero(x)/max(1,np.count_nonzero(b))
    if density<.65:
        b=recover(b,infer(model['texture'],rgb,x),density,lambda:rgb)
        p=experts_predict([model[f'expert{i}'] for i in range(1,6)],model['gate'],rgb,x)
        b=select(b,p)
    # A Chebyshev radius of three. Use only locations where Phase was not overridden.
    padded=np.pad(b,3,mode='symmetric')
    lo=np.logical_and.reduce([padded[:,j:j+w] for j in range(7)])
    hi=np.logical_or.reduce([padded[:,j:j+w] for j in range(7)])
    band=np.logical_or.reduce([hi[j:j+h] for j in range(7)]) & ~np.logical_and.reduce([lo[j:j+h] for j in range(7)])
    y,c=np.nonzero(band & (x==0) & ((phase>=105)==b))
    if len(y):
        cols=(w+T-1)//T
        ids,idx=np.unique(y//T*cols+c//T,return_inverse=True)
        idx=idx.ravel()
        def cut(a):
            pads=((M,M+(-h)%T),(M,M+(-w)%T))
            z=np.pad(a,pads+((0,0),) if a.ndim==3 else pads,mode='symmetric')
            return np.lib.stride_tricks.sliding_window_view(z,(T+2*M,T+2*M),axis=(0,1))[::T,::T][ids//cols,ids%cols]
        chips=np.concatenate([cut(rgb),cut(x)[:,None]],1)
        ens=[model[f'prior{i}'] for i in range(1,6)]
        q=forward(chips,ens,model['ref'],False)
        b[y,c]=q[idx,0,y%T,c%T]>=112
    return b.astype(np.uint8)
"""
test=[md('# CS5489 · Group 32 | V10 inference\nRun in the folder containing model.pth. Set the three paths below. Python 3.10+, PyTorch 2.6, NumPy, pandas and Pillow with WebP support. CUDA recommended. CPU runs in float32 and can differ near thresholds. Use original RGB files without resizing.'),code(setup),md('## Decoder evidence and network definitions'),code(arch),md('## Native tiles and sparse-region recovery'),code(helpers),md('## Checkpoint loader and contour correction'),code(runtime),t[4],t[5],t[6],t[7]]
save(test,'test.ipynb')
if 'smoke' in sys.argv:
    from native_data import Archive,decode
    from tempfile import TemporaryDirectory
    a=Archive(True)
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        keys=['005001','005053','005346','005002']
        for k in keys:(d/(k+'.webp')).write_bytes(a.z.read(a.names[k]))
        env={}
        for cell in test:
            if cell.cell_type=='code':
                if 'def run_test' in cell.source:env.update(test_dir=d,model_path=O/'model.pth',output_csv=d/'out.csv')
                exec(cell.source,env)
        expected={r['ID']:r['Predicted'] for r in csv.DictReader(open(A/'v10/v10_submission.csv'))}
        for row in csv.DictReader(open(d/'out.csv')):
            k=row['ID']
            sh=tuple(int(a.rows[k][f]) for f in ('height','width'))
            print(k,'changed pixels', (decode(expected[k],*sh)!=decode(row['Predicted'],*sh)).sum())

if 'report' not in sys.argv:sys.exit()
import pandas as pd,io
def pack(x):return base64.b64encode(zlib.compress(x,9)).decode()
def table(path):return pd.read_csv(path,dtype={'ID':str})
pair=table(A/'v10/paired.csv').merge(table(A/'v5_val.csv')[['ID','score']].rename(columns={'score':'V5'}),on='ID',validate='one_to_one')
val=table(R/'data_split/val_split.csv')
pair=pair.merge(val[['ID','area_ratio']],on='ID',validate='one_to_one')
summary=json.loads((A/'v10/results.json').read_text())
def textcell(x):
    c=code(x)
    c.metadata['jupyter']={'source_hidden':True}
    return c
report=[md("""# Localising AI edits at native resolution
**CS5489 · Group 32 · Project report**

Can a decoder constraint localise an edit even when the content looks plausible? We first identify colours inconsistent with an integer JPEG decoder. We learn to complete the gaps and correct a narrow contour with out-of-fold texture predictions. On 500 validation images set aside for a fixed-rule comparison, this improves the mean score from **0.991251 to 0.992222**. The largest individual regression comes from a tiny region.

### Running this notebook

Run all cells beside `test.ipynb` and `model.pth`. The default run recomputes comparisons from embedded per-image experiment records and loads the actual checkpoint. Set **ARCHIVE** to the original competition ZIP for the live examples. The appendix contains the complete training sources. Set **RETRAIN** to train in a fresh directory or **FULL_VALIDATION** to score the packaged model on all 750 validation images. Training requires CUDA. The report uses Python 3.10+, Torch 2.6, NumPy, pandas, Pillow, Matplotlib and Jupyter. The inference notebook requires only Torch, NumPy, pandas and Pillow.

## 1 · Evaluation protocol

Given an RGB image, predict a binary mask in the original coordinate system. We use the supplied column-major, one-based run-length encoding. Each image receives equal weight. For a nonempty reference the score is

$$S=0.7\\frac{TP}{TP+FP+FN}+0.3\\frac{TP}{TP+FN}.$$

Both masks empty earns one and a single empty mask earns zero. The recall term favours recovering uncertain positives, while IoU penalises overexpansion. In a 6,000-pixel target, 600 extra pixels alone reduce the score to about 0.936.

Of 5,000 labelled images, 3,750 train the networks and 750 support development. The remaining 500 local images were excluded from this iteration. The 500 unlabelled competition images are a separate population. With seed 907, the first 250 development IDs calibrate the V10 rule and the other 500 check it. Earlier versions used this development pool, so this check cannot estimate performance on a fresh blind test without bias."""),
code("""from pathlib import Path
import sys, io, json, base64, zlib, subprocess, zipfile, csv, hashlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
import matplotlib.pyplot as plt
from IPython.display import display
ARCHIVE = Path('AIGC Detection Dataset 2026.zip').resolve()
RETRAIN = False
FULL_VALIDATION = False
WORK = Path('reproduction').resolve()
def unpack(s):
    return zlib.decompress(base64.b64decode(s))
def frame(s):
    return pd.read_csv(io.BytesIO(unpack(s)),dtype={'ID':str,'group':str})
print('Torch',str(torch.__version__), 'NumPy',np.__version__, 'CUDA',torch.cuda.is_available())"""),
textcell('# Recorded split manifests, training log, parameter sweep and paired scores. No image masks.\n'+
'\n'.join(f"{k}=frame({pack(v)!r})" for k,v in dict(train=(R/'data_split/train_split.csv').read_bytes(),val=(R/'data_split/val_split.csv').read_bytes(),pairs=pair.to_csv(index=False).encode(),sweep=(A/'v10/calibration.csv').read_bytes(),history=pd.read_json(A/'colour_history.jsonl',lines=True).to_csv(index=False).encode()).items())),
code("""assert train.ID.nunique()==3750 and train.group.nunique()==3750
assert val.ID.nunique()==750 and set(val.ID).isdisjoint(train.ID)
assert set(pairs.ID)==set(val.ID) and pairs.ID.is_unique
order=np.random.default_rng(907).permutation(val.ID.to_numpy())
assert set(order[:250])==set(pairs.query("partition=='calibration'").ID)
display(pd.concat([train,val]).groupby('split').area_ratio.agg(['size','min','median','max']))
print('Validation targets under 1%:',sum(pairs.area_ratio<.01))"""),
md("""## 2 · Method

**Colour evidence.** Enumerate integer Y, Cb and Cr triples and apply fixed-point RGB conversion with clipping. A 24-bit lookup marks colours outside this decoder's attainable set. The test is specific to this decoder. Recompression or a different colour pipeline can erase or introduce evidence. We use original pixels throughout. On sampled training boundaries the incompatible fraction rose from 40.0% in the first interior layer to 73.2% in the fifth. A mask made solely from this evidence would miss many edge pixels.

**Completion.** ColourNet consumes local colour differences, channel clipping and decoder evidence. Phase adds rounded chroma differences. It predicts at native resolution in 192-pixel tiles with 16-pixel margins. We restrict support to nearby evidence and recover saturated regions with strong perimeter support. A second route can use a dilated context model when evidence covers less than 60% of the coarse area and context proposes more than 5% extra. This prevents arbitrary filling of backgrounds touching the frame.

**Sparse images.** Below 65% evidence density, a texture network adds high-confidence pixels. A five-fold mixture of local, dilated and forensic experts examines aligned 8×8 cells, including AC magnitudes and distances to eight candidate quantisation grids. A small learned gate combines logits. We allow additions only if coherent proposed cells cover at least 2% of the coarse foreground. This gate did not fire on natural validation images, so V7 and V8 were identical there. It fired on seven public images. Their accuracy is unknown.

**Contour correction.** Sort training groups by foreground ratio and shuffle five fold assignments within each consecutive group of five. Four 96×96 crops per image give 15,000 out-of-fold Texture priors. Each prior comes from a model trained on the other 3,000 images. Only this prior is out of fold. The V9 boundary network already saw training crops. A unique group ID cannot rule out near-duplicate content.

V10 starts from the V9 weights and adds eight channels. For each chroma channel and both axes, the residual $a-3b+3c-d$ compares two estimates of the central sample under a twofold interpolation hypothesis. We include its clipped value and an indicator for magnitude above three. We measured this violation in 2.98% of compatible clean windows and 9.56% of compatible edited windows in a training-fold probe. This motivates a learned feature rather than a hard rule.

For a prior decision $b=1[p \\geq 0.4]$, train actions **keep**, **remove** and **add**. Mask the impossible action before softmax. The foreground probability is $P(add)+bP(keep)$. The loss is 0.3 cross-entropy, 0.2 boundary cross-entropy, 0.4 soft IoU loss and 0.1 recall loss. Overlap losses use smoothing of 10 pixels per crop. Each batch of 24 includes 7 FP-centred, 7 FN-centred, 4 sparse and 6 random crops. Sampling pools may overlap.

At inference, average five Texture probabilities and two corrector views (identity and 180° rotation). Change only pixels within three pixels of the V8 contour that lack direct evidence and agree with the earlier Phase decision. V9 and V10 preserve exactly the same pixels outside this band. Consequently the inference checkpoint can omit the V9 training initialiser."""),
code("""# Load the same inference definitions used by the submitted evaluator.
# Only run the trusted implementation cells of this submission, never the CSV driver.
test_book=json.loads(Path('test.ipynb').read_text(encoding='utf8'))
api={}
for i in (1,3,5,7):
    exec(''.join(test_book['cells'][i]['source']),api)
net=api['load_model'](Path('model.pth'),api['device'])
print('Loaded modules:',len(net),'Parameters:',f'{sum(p.numel() for p in net.parameters()):,}')
print('Model SHA256',hashlib.sha256(Path('model.pth').read_bytes()).hexdigest())
display(history[history.step.isin([1,100,500,1000,2000,3000,4000])].drop(columns='seconds'))"""),
md("""The table shows recorded ColourNet training batches. Patch IoU rises from 0.565 at step 1 to 0.973 at step 4,000. The sampling distribution overrepresents contours, so whole-image validation determines the final settings.

## 3 · Parameter comparisons

We search the integer probability threshold and a hysteresis margin. A margin of 15 reduces the threshold on current foreground pixels and increases it on background pixels. The selection objective is the average paired improvement minus half its standard error on 250 calibration images. The alternatives include retaining V9, changing only its threshold, and equal-weight probability blends."""),
code("""direct=sweep.query("method=='direct'")
display(direct.pivot(index='cut',columns='margin',values='score').round(7))
display(sweep.loc[sweep.groupby('method').objective.idxmax()].round(7))
winner=sweep.loc[sweep.objective.idxmax()]
assert (winner.method,winner.cut,winner.margin)==('direct',112,0)"""),
md("""The score changes by just 0.000006 between 105 and 112 at zero margin. The evidence for a particular threshold is weak. The stronger comparison is against a retuned V9 and against turning off the new inputs at the chosen operating point."""),
code("""check=pairs.query("partition=='check'")
methods=['V5','V9','threshold','no_aux','blend','phase','V10']
display(pd.DataFrame({'calibration':pairs.query("partition=='calibration'")[methods].mean(),
                      'check':check[methods].mean(),'all':pairs[methods].mean()}).round(7))
def compare(df):
    d=(df.V10-df.V9).to_numpy()
    boot=np.random.default_rng(99).choice(d,(5000,len(d))).mean(1)
    return pd.Series(dict(n=len(d),wins=(d>0).sum(),losses=(d<0).sum(),gain=d.mean(),
                          low=np.quantile(boot,.025),high=np.quantile(boot,.975)))
display(pd.DataFrame({k:compare(v) for k,v in {'all':pairs,'check':check,
    'small':pairs[pairs.area_ratio<.01],'public-like':pairs.nlargest(187,'local_weight')}.items()}).T.round(7))
fig,ax=plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
for m,g in direct.groupby('margin'):
    ax[0].plot(g.cut,g.gain*10000,'o-',label=f'Margin {m}')
ax[0].legend();ax[0].set(xlabel='Threshold / 255',ylabel='Gain × 10,000',title='Calibration · direct correction')
ax[1].hist((check.V10-check.V9)*10000,bins=45,color='#137976')
ax[1].axvline(0,color='black',ls='--')
ax[1].set(xlabel='Paired gain × 10,000',ylabel='Images',title='Fixed rule · 500 validation images')
plt.show()"""),
md("""The fixed rule improves **458 of 500** check images. Its paired bootstrap interval is [+0.000844, +0.001099]. Resampling images captures sample variability but omits training variance and domain shift. With the new residual channels zeroed at inference (`no_aux`), check performance drops by 0.000450. This intervention measures reliance on those features. A separately retrained ablation would be necessary to isolate their causal effect. The two blends use V9 or Phase with the new probability. Neither beats direct correction.

## 4 · Where does it fail?

The three cases below were flagged in earlier error analysis. They illustrate failure mechanisms and are not a random sample."""),
code("""examples=['000384','000167','003197']
display(pairs.set_index('ID').loc[examples,['area_ratio','V9','V10','fp9','fn9','fp10','fn10']].round(6))
print('Largest regression',pairs.loc[pairs.gain.idxmin(),'ID'])
print('Weighted by input similarity:',np.average(pairs[['V9','V10']],axis=0,weights=pairs.local_weight))""")]

mods=['native_data','jpeg_grid','grid_patches','grid_model','context_net','aligned_chips','detail_v4','phase_v4','texture7','v8_train','v9_oof','v9_train','v10_train']
report.extend([code("""def decode(rle,h,w):
    mask=np.zeros(h*w,dtype=np.uint8)
    for start,length in np.fromstring(rle,dtype=np.int64,sep=' ').reshape(-1,2):
        mask[start-1:start-1+length]=1
    return mask.reshape(h,w,order='F')

def evaluate(ids,model,draw=False):
    rows=[]
    assert set(ids)<=set(val.ID)
    if draw:
        fig,axes=plt.subplots(len(ids),3,figsize=(10,3*len(ids)),squeeze=False,layout='constrained')
    with zipfile.ZipFile(ARCHIVE) as z:
        files=[p for p in z.namelist() if not p.startswith('__MACOSX/')]
        names={Path(p).stem:p for p in files if '/train/images/' in p and p.endswith('.webp')}
        csv.field_size_limit(20000000)
        with io.TextIOWrapper(z.open(next(p for p in files if Path(p).name=='train.csv')),encoding='utf-8-sig') as f:
            labels={r['ID']:r['annotation'] for r in csv.DictReader(f) if r['ID'] in ids}
        for j,k in enumerate(ids):
            image=Image.open(io.BytesIO(z.read(names[k]))).convert('RGB')
            m=api['predict_binary_mask'](model,image,api['device']).astype(bool)
            y=decode(labels[k],image.height,image.width).astype(bool)
            tp=int((m&y).sum());fp=int((m&~y).sum());fn=int((~m&y).sum())
            iou=tp/(tp+fp+fn) if tp+fp+fn else 1.
            recall=tp/(tp+fn) if tp+fn else float(fp==0)
            rows.append([k,iou,recall,.7*iou+.3*recall,fp,fn])
            if draw:
                # Centre the zoom on the 96-pixel cell with most errors.
                err=m^y
                h,w=y.shape
                grid=np.pad(err,((0,-h%96),(0,-w%96))).reshape((h+95)//96,96,(w+95)//96,96).sum((1,3))
                r,c=np.array(np.unravel_index(grid.argmax(),grid.shape))*96+48
                box=np.s_[max(0,r-100):r+100,max(0,c-100):c+100]
                a,b=m[box],y[box]
                overlay=np.stack([a&~b,a&b,b&~a],axis=-1).astype('uint8')*255
                rgb=np.asarray(image)[box]
                for ax,img,title in zip(axes[j],[rgb,api['evidence'](rgb),overlay],[k+' · RGB','Decoder evidence','FP red / TP green / FN blue']):
                    ax.imshow(img,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
                    ax.set_title(title,fontsize=10);ax.axis('off')
    if draw:plt.show()
    return pd.DataFrame(rows,columns=['ID','IoU','Recall','Score','FP','FN'])

if ARCHIVE.is_file():
    live=evaluate(examples,net,True)
    display(live)
    if FULL_VALIDATION:
        scores=evaluate(val.ID.tolist(),net)
        display(scores.mean(numeric_only=True))
        scores.to_csv('replayed_validation.csv',index=False)
elif FULL_VALIDATION or RETRAIN:
    raise FileNotFoundError(ARCHIVE)
else:
    print('Set ARCHIVE to replay the images. Recorded comparisons are available above.')"""),
md("""**000384.** At 0.122% foreground, the model increases FP from 866 to 944 and FN from 11 to 45. The largest regression in this run shows that removing a thin strip uniformly would also risk damaging true pixels. A small-object expansion gate should be tested on a fresh split.

**000167.** False positives fall by 596, with 39 additional missed pixels. This is a favourable precision–recall trade for a large foreground. The comparison alone cannot identify saturation recovery as the cause.

**003197.** Four fewer false positives and two fewer missed pixels raise the score by 0.00182. Most of its 147 earlier false negatives persist. The narrow correction band limits how far the contour can move.

## 5 · Generalisation and conclusions

The team recorded public scores of 0.98139, 0.98268 and 0.98281 for V7, V8 and V9. **V10 has no leaderboard result in this report.** V9 scored 0.99134 locally. A five-fold logistic domain classifier with standardised linear and squared terms separated validation from unlabelled public inputs with AUC 0.527 using 14 global image features and 0.752 using the distribution of decoder evidence in 4, 16 and 64 pixel cells. No class labels or filenames entered this classifier. These results are from the recorded domain experiment.

For a public-class probability $p$, the diagnostic weight is proportional to $1.5p/(1-p)$ clipped to [0.1, 10]. This brings the V9 estimate to 0.98983, still above its public score. Nine public images have lower evidence density than any validation image under the earlier coarse masks. Importance weighting cannot recover missing support. These weights never determine training or selection.

The main gain is consistent across images, including small targets. Weak evidence remains the largest uncertainty for deployment. A useful next experiment is to train a separate recovery model on simulated chroma loss and validate it on naturally sparse images. The method also has a hard failure mode when an entire input has no decoder evidence: it returns an empty mask.

---

## Appendix · Reproducible training

These cells contain the actual training modules. Expand collapsed code to inspect each implementation. With RETRAIN disabled they compile in memory. Enable it above for a new CUDA run in an unused WORK directory. The original ZIP must contain the competition train.csv and train/images/*.webp under its dataset folder. Allow tens of GB for temporary crops and feature arrays. The original run used an RTX 2060, Torch 2.6.0+cu124 and mixed precision. Fixed seeds reproduce sampling. GPU kernels can introduce numerical differences.

| Stage | Updates | Purpose |
|---|---:|---|
| Colour / context | 4,000 / 3,200 | Evidence completion |
| Detail / Phase | 8,200 / 6,000 | Native edge features |
| Texture | 6,300 | Sparse recovery |
| Experts / gate | 5 × 2,400 / 1,400 | Out-of-fold fusion |
| Texture priors | 5 × 1,500 | Excluded-fold crops |
| V9 / V10 | 6,400 / 3,600 | Initialisation and action prediction |

The original fold assignments are reconstructed from the embedded split manifests. Each stage runs in its own process to release GPU memory. A newly trained bundle is saved separately from the submitted checkpoint."""),
code("sources = {}")])
for mod in mods:
    src=read(mod)
    if mod=='native_data':src=src.replace('ROOT.parent / "AIGC Detection Dataset 2026.zip"','Path(__import__("os").environ["CS5489_ARCHIVE"])')
    assert "'''" not in src
    report.append(textcell(f"# {mod}.py\nsources[{mod!r}]=r'''{src}'''"))
report.append(code("""for name,source in sources.items():
    compile(source,name+'.py','exec')
print('Compiled',len(sources),'training modules.')
paths="""+repr(paths)+"""
def train_pipeline():
    import os
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for training')
    WORK.mkdir(parents=True,exist_ok=False)
    src=WORK/'src'
    out=WORK/'artifacts/native'
    for folder in [src,out,WORK/'data_split']:folder.mkdir(parents=True)
    for name,df in [('train',train),('val',val)]:
        df.to_csv(WORK/'data_split'/(name+'_split.csv'),index=False)
    for name,body in sources.items():
        (src/(name+'.py')).write_text(body,encoding='utf8')
    def run(name,*args):
        subprocess.run([sys.executable,'-u',str(src/(name+'.py')),*args],cwd=WORK,
                        env=dict(os.environ,CS5489_ARCHIVE=str(ARCHIVE)),check=True)
    run('native_data')
    run('grid_patches','--rgb')
    run('grid_model','--rgb','--steps','4000')
    run('context_net')
    run('aligned_chips','--rgb')
    for name in ['detail_v4','phase_v4','texture7','v8_train','v9_oof','v9_train','v10_train']:
        run(name)
    bundle={k:torch.load(out/(v+'.pt'),map_location='cpu',weights_only=True) for k,v in paths.items()}
    dest=WORK/'model.pth'
    torch.save(bundle,dest)
    return api['load_model'](dest,api['device'])

if RETRAIN:
    del net
    torch.cuda.empty_cache()
    trained=train_pipeline()
    replay=evaluate(val.ID.tolist() if FULL_VALIDATION else examples,trained)
    display(replay.mean(numeric_only=True))
    replay.to_csv(WORK/'validation.csv',index=False)
else:
    print('Recorded analysis complete. Full retraining disabled.')"""))
save(report,'project_report.ipynb')
from nbclient import NotebookClient
from tempfile import TemporaryDirectory
with TemporaryDirectory() as tmp:
    import shutil
    for name in ['test.ipynb','model.pth']:shutil.copy(O/name,tmp)
    book=nb.read(O/'project_report.ipynb',4)
    original=book.cells[1].source
    book.cells[1].source=original.replace("Path('AIGC Detection Dataset 2026.zip').resolve()",f"Path({str(R.parent/'AIGC Detection Dataset 2026.zip')!r})")
    NotebookClient(book,timeout=240,kernel_name='python3',resources={'metadata':{'path':tmp}}).execute()
    book.cells[1].source=original
    nb.validate(book)
    nb.write(book,O/'project_report.ipynb')
    print('Report executed')

