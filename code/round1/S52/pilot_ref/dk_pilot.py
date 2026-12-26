import sys, glob, random, re, json, math
import numpy as np, torch
sys.path[:0]=['<archive>/code/anchor','<archive>/code/main_campaign/code']
import h2lab
from b0_sweep import load_geometry
torch.set_num_threads(8)
geoms=load_geometry('<archive>/data/geometry_compact.npz')
random.seed(1)
rows=[]
for model in ('llama','qwen'):
    fs=[f for f in sorted(glob.glob(f'<archive>/data/captures/{model}/*.pt')) if int(re.fullmatch(r'(.+)_(\d+)\.L(\d+)\.pt',f.split('/')[-1]).group(2))>=4]
    for f in random.sample(fs,14):
        m=re.fullmatch(r'(.+)_(\d+)\.L(\d+)\.pt',f.split('/')[-1]); layer=int(m.group(3))
        for hi in (0,1):
            q,k,v,scale,meta=h2lab.load_capture(f,hi,'cpu',torch.float64)
            geom=geoms[f'{model}.L{layer}.h{hi}']
            root=torch.as_tensor(geom['root'],dtype=torch.float64)
            for wname,start,length in h2lab.window_spec(q.shape[0]):
                kh=k[:start]; a=q[start]; nh=kh.shape[0]
                sa=scale*(kh@a); wa=torch.softmax(sa,0); kbar=wa@kh; kc=kh-kbar
                W=math.sqrt(scale)*kc@root   # whitened deviations (rows)
                J=(W*wa[:,None]).T@W; J=(J+J.T)/2
                mH=max(1,int(round(nh/128)))
                mask=h2lab.topk_mask(wa,mH)
                JH=(W*(wa*mask)[:,None]).T@W; JH=(JH+JH.T)/2
                JO=J-JH
                ev,U=torch.linalg.eigh(J); o=torch.argsort(ev,descending=True); ev=ev[o]; U=U[:,o]
                evH,UH=torch.linalg.eigh(JH); oH=torch.argsort(evH,descending=True); evH=evH[oH]; UH=UH[:,oH]
                r=8; B=U[:,:r]; BH=UH[:,:r]
                s=torch.linalg.svdvals(B.T@BH).clamp(max=1); sin_F=float(torch.sqrt((1-s**2).sum()))
                JO2=float(torch.linalg.matrix_norm(JO,2)); JOF=float(torch.linalg.matrix_norm(JO,'fro')); trO=float(torch.trace(JO))
                gap=float(ev[r-1]-ev[r]); topE=float(ev[:r].sum())
                yws=2*min(math.sqrt(r)*JO2,JOF)/gap if gap>0 else float('inf')
                dgap=float(evH[r-1]-ev[r]); res=float(torch.linalg.matrix_norm(JO@BH,'fro'))
                dk_res=res/dgap if dgap>0 else float('inf')
                EH=float(torch.trace(B.T@JH@B)/topE)
                cap=float(torch.trace(BH.T@J@BH)/topE)
                ivb=1-min(r*JO2,trO)/topE
                rows.append(dict(model=model,layer=layer,head=hi,window=wname,N=nh,ess=float(1/(wa**2).sum()),
                    T=float((wa*(~mask)).sum()),gap_rel=gap/float(ev[r-1]),JO2_over_gap=JO2/gap if gap>0 else None,
                    sinF=sin_F,yws=yws,dk_res=dk_res,EH=EH,captured=cap,ivbound=ivb,trO_over_topE=trO/topE))
json.dump(rows,open('dk_pilot.json','w'),indent=1)
import statistics as st
def q(x,p): x=sorted(x); return x[int(p*(len(x)-1))]
for model in ('llama','qwen'):
    R=[r for r in rows if r['model']==model]
    print(model,len(R))
    for key in ('sinF','yws','dk_res','EH','captured','ivbound','gap_rel','T','trO_over_topE'):
        xs=[r[key] for r in R]
        print(f'  {key:14s} q10={q(xs,.1):.3g} med={q(xs,.5):.3g} q90={q(xs,.9):.3g}')
    print('  frac yws<sqrt8:',np.mean([r['yws']<math.sqrt(8) for r in R]),' frac yws<1:',np.mean([r['yws']<1 for r in R]),' frac dk_res<1:',np.mean([r['dk_res']<1 for r in R]))
    print('  captured>=EH all:',all(r['captured']>=r['EH']-1e-9 for r in R),' frac ivbound>0:',np.mean([r['ivbound']>0 for r in R]))
