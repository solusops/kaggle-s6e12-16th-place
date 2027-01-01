from final_choice import *
from weight import segments
rootdir=Path('submissions_final_20261231')
def raw(k):
 b=np.load(rootdir/(k+'.npz'))
 assert np.array_equal(b['fold'],f)
 return np.r_[b['oof'],b['test']]
def ort(v,*args):
 u=np.empty_like(v)
 for j in segments:
    X=np.column_stack([np.ones(len(j))]+[a[j] for a in args])
    u[j]=v[j]-X@np.linalg.lstsq(X,v[j],rcond=None)[0]
 return u
def sc(v,t=.004):return t*v/v[:N].std()
def build():
 bank,h,steps=anchors()
 x=bank['27']
 H,_=tools()
 files={}
 def add(k,p):
    q=p.with_name(p.name.replace('_oof','_test'))
    files[k]=[sha(p),sha(q)]
    v,t=[np.load(i).astype(float).ravel() for i in (p,q)]
    assert len(v)==N and len(t)==M and np.isfinite(v).all() and np.isfinite(t).all()
    H[k]=gauss(np.r_[v,t])
 add('v',next(d.glob('tabpfn4_50k_runs_415/V33*/415*oof_logit.npy')))
 for n in ['cb','tabm']:add(n,d/'gpt2_hybrid_394v2_7backbone'/('394v2_'+n+'_hybrid_oof_logit.npy'))
 for n in ['small','neo']:add(n,next(d.glob('pulled_408_'+n+'_raw/*_oof.npy')))
 add('old',next(d.glob('clean_cross_backbone_fieldllr_tabm_394/*_oof.npy')))
 add('M23',next(d.glob('clean_deotte_m23_bce_411/*_oof.npy')))
 add('icl2',next(d.glob('pro6k_tabicl2_raw27/*_oof_logit.npy')))
 H['new']=(H['cb']+H['tabm'])/2
 H['eng']=(H['small']+H['neo'])/2
 sp={k:round(corr(unit(v[N:]),unit(x[N:])),6) for k,v in H.items() if k in files}
 print('Spearman',sp,flush=True)
 assert min(sp.values())>.85
 def dist(a,b):return ort(-abs(H[a]-H[b]),x,x*x,x**3)
 def prod(a,t):
    e=H[a]-x
    return ort(e*t,e)
 v=H['v']
 blocks={'anti':.6*(steps['antiQ_step']+steps['absPFN_step']),'gpu':raw('A1_live_plusGPU5_ZeroFit')-x,
 'v33':sc(dist('v','V2'))+sc(prod('v',-abs(v-H['V19'])))+sc(dist('v','GPT'),.003)}
 for n,group in [('pfn',['v','V19','V2','icl2']),('gpt',['eng','M23','GPT']),('hybrid',['cb','tabm','old']),('mix',['v','eng','new','icl2','GPT','tab'])]:
    guard()
    mat=np.stack([H[k] for k in group])
    spread=np.std(mat,axis=0)
    e=mat.mean(0)-x
    blocks[n+'_spread']=sc(ort(-spread,x,x*x,x**3))
    blocks[n+'_trust']=sc(ort(-e*spread,e))
    blocks[n+'_risk']=sc(ort(e*x,e))
 for a,b in [('new','old'),('eng','GPT'),('v','V19'),('new','v'),('icl2','v'),('tabm','cb')]:
    t=H[a]-H[b]
    blocks[a+'_'+b+'_risk']=sc(ort(t*x,t))
    blocks[a+'_'+b+'_trust']=sc(ort(-t*abs(t),t))
 return x,blocks,sp,files
def screen(x,B):
 guard()
 j=np.where(f<3)[0]
 a=auc(x[j],y[j]);rt=unit(x[N:])
 rows={}
 for k,t in B.items():
    ratio=t[N:].std()/t[:N].std()
    signset=[1] if k in ('anti','gpu','v33') else [1,-1]
    g,s=max(((auc(x[j]+s*t[j],y[j])-a)*1e5,s) for s in signset)
    rows[k]=[float(g),s,float(ratio)]
 ranked=sorted(rows,key=lambda k:-rows[k][0])
 print('train',[(k,np.round(rows[k],3)) for k in ranked[:10]],flush=True)
 chosen={}
 for k in ranked:
    gain,s,r=rows[k]
    if gain<=0 or not .89<=r<=1.18 or any(abs(corr(B[k][N:],t[N:]))>.55 for t in chosen.values()):continue
    if k not in ('gpu','v33') and gain<.42:continue
    chosen[k]=s*B[k]
    if len(chosen)>=5:break
 print('selected',list(chosen),flush=True)
 t=sum(chosen.values())
 result={'train':rows,'chosen':list(chosen),'combined':compare(x,x+t)}
 for k in set(chosen)|{'gpu','anti','v33'}:
    result[k]=compare(x,x+rows[k][1]*B[k])
 for k,r in result.items():
    if 'folds' in r:print(k,np.round([r['delta'],r['paired_se'],*r['folds'],r['rankR']],3),flush=True)
 return result
if __name__=='__main__':
 x,B,sp,files=build()
 r=screen(x,B)
 dump('endgame.json',dict(r,sp=sp,hashes=files))
 np.savez(out/'endgame_steps.npz',**B)
