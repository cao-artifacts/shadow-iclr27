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
            d=k.shape[1]
            for wname,start,length in h2lab.window_spec(q.shape[0]):
                kh=k[:start]; a=q[start]; nh=kh.shape[0]
                sa=scale*(kh@a); wa=torch.softmax(sa,0); kbar=wa@kh; kc=kh-kbar
                W=math.sqrt(scale)*kc@root
                J=(W*wa[:,None]).T@W; J=(J+J.T)/2
                ev=torch.linalg.eigvalsh(J).flip(0)
                trJ=float(ev.sum()); top8=float(ev[:8].sum())
                for frac in (128,64,16):
                    mH=max(1,int(round(nh/frac)))
                    mask=h2lab.topk_mask(wa,mH)
                    T=float((wa*(~mask)).sum())
                    WH=W[mask]
                    # projection onto span{w_j: j in H}
                    Uh,Sh,_=torch.linalg.svd(WH.T,full_matrices=False)
                    rk=int((Sh>Sh[0]*1e-10).sum()) if Sh.numel() else 0
                    P=Uh[:,:rk]@Uh[:,:rk].T
                    trIP=float(torch.trace((torch.eye(d,dtype=torch.float64)-P)@J))
                    JO=(W*(wa*(~mask))[:,None]).T@W
                    trO=float(torch.trace(JO))
                    nrm2=(W[~mask]**2).sum(1)
                    Tmax=T*float(nrm2.max()) if nrm2.numel() else 0.0
                    kdev=(kc[~mask]**2).sum(1)
                    RB=scale*float(torch.linalg.matrix_norm(root,2))**2*T*float(kdev.max()) if kdev.numel() else 0.0
                    tail=float(ev[mH:].sum()) if mH<d else 0.0
                    rows.append(dict(model=model,layer=layer,head=hi,window=wname,N=nh,frac=frac,m=mH,
                        tail_over_trJ=tail/trJ, trIP_over_trJ=trIP/trJ, trO_over_trJ=trO/trJ, Tmax_over_trJ=Tmax/trJ,
                        RB_over_trJ=RB/trJ, Tmax_over_top8=Tmax/top8, trO_over_top8=trO/top8,
                        chain_ok=(tail<=trIP*(1+1e-9)+1e-12) and (trIP<=trO*(1+1e-9)+1e-12) and (trO<=Tmax*(1+1e-9)+1e-12) and (Tmax<=RB*(1+1e-9)+1e-12)))
json.dump(rows,open('rankm_pilot.json','w'),indent=1)
def qq(x,p): x=sorted(x); return x[int(p*(len(x)-1))]
for model in ('llama','qwen'):
  for frac in (128,64,16):
    R=[r for r in rows if r['model']==model and r['frac']==frac]
    inf=[r for r in R if r['m']<128]
    print(model,frac,'n=',len(R),'m<d:',len(inf),'chain_ok all:',all(r['chain_ok'] for r in R))
    for key in ('tail_over_trJ','trIP_over_trJ','trO_over_trJ','Tmax_over_trJ','RB_over_trJ','Tmax_over_top8','trO_over_top8'):
        xs=[r[key] for r in (inf if key in('tail_over_trJ','trIP_over_trJ') else R)]
        if xs: print(f'   {key:16s} q10={qq(xs,.1):.3g} med={qq(xs,.5):.3g} q90={qq(xs,.9):.3g}')
    if inf:
        print('   frac(m<d windows) Tmax<trJ (rank-m remark nontrivial vs trivial bound tr J):', np.mean([r['Tmax_over_trJ']<1 for r in inf]))
    print('   frac Tmax_over_top8<1 (Ky Fan via Tmax nonvacuous):',np.mean([r['Tmax_over_top8']<1 for r in R]),' frac trO_over_top8<1:',np.mean([r['trO_over_top8']<1 for r in R]))
