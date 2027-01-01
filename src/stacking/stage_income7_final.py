"""Export fixed per-row income evidence. Never pool rows by income."""
from endgame import *
import re
guard()
parent=out/'A1_27u_CB008_V33_extra27.npz'
assert sha(parent)==get(parent.with_suffix('.json'))['npz_sha']
b=np.load(parent)
assert np.array_equal(f,b['fold'])
files=re.findall(r'D / "([^"]+field_llr.npy)"',Path('_tmp/train_394v2_gpt2_hybrid_7backbone_local.py').read_text())
assert len(files)==14
srcs={p:sha(d/p) for p in files}
assert pd.read_csv('data_raw/train.csv',nrows=0).columns[3]=='monthly_income'
def build(split,index,n):
 a={files[i].split('/')[0]+'/'+Path(files[i]).parent.name:np.load(d/files[i],mmap_mode='r')[:,2] for i in range(index,14,2)}
 assert len(a)==7 and all(len(t)==n and np.isfinite(t).all() for t in a.values())
 cols=list(a.values())
 return list(a),(sum(cols[:2])/2-sum(cols[2:])/5).astype(float)
na,aa=build('oof',0,N);nb,ab=build('test',1,M)
assert na==nb
x=np.r_[b['oof'],b['test']]
t=sc(ort(np.r_[aa,ab],x,x*x,x**3),.003)
assert np.allclose(t,np.load(out/'fields7.npz')['new-old_2'],rtol=0,atol=1e-12)
z=x+t
live=anchors()[0]['27']
assert np.array_equal(np.r_[b['live_oof'],b['live_test']],live)
r=get(out/'income7.json')['combined']
assert abs(1e5*(auc(z[:N])-auc(live[:N]))-r['delta'])<1e-7
assert np.isfinite(z).all() and abs(corr(unit(z[N:]),unit(live[N:]))-r['test_sp'])<1e-9
fail=raw('A1_27u_C5plusGPU_MaxGain')
rt=unit(live[N:])
ids=pd.read_csv('data_raw/sample_submission.csv').id
assert np.array_equal(ids,np.arange(N,N+M))
name='A1_27u_CB008_V33_income7'
p=out/(name+'.csv')
pd.DataFrame({'id':ids,'attrition':unit(z[N:])}).to_csv(p,index=False,float_format='%.14f')
h=checked_csv(p,z,'')
np.savez(p.with_suffix('.npz'),fold=f,oof=z[:N],test=z[N:],income_oof=t[:N],income_test=t[N:])
m=dict(csv_sha=h,npz_sha=sha(p.with_suffix('.npz')),parent_sha=sha(parent),train_columns=na,deploy_columns=nb,source_hashes=srcs,base=60784531,oof=auc(z[:N]),metrics=r,sdR=z[N:].std()/z[:N].std(),stepR=(z-live)[N:].std()/(z-live)[:N].std(),move_corr_failed=corr(unit(z[N:])-rt,unit(fail[N:])-rt),formula='Parent + .003 OOF SD on the within-row mean of 2 full-vocab income LLRs minus mean of 5 older income LLRs. Residual against cubic parent score separately per fold and test.',warning='Historical reused labels. Income selected among 162 field directions using 0-2. 3-4 sensitivity only. Inherits original MaxGain and 394v2 OOF inputs.')
dump(name+'.json',m)
print(h,m['oof'],m['sdR'],m['stepR'],m['move_corr_failed'],r)
