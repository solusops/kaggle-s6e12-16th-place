"""MaxGain candidate using existing 27u corrections, V33 and #394v2. No C series predictions."""
from endgame import *
bank,h,steps=anchors()
x=bank['27']
B=np.load(out/'endgame_steps.npz')
checks=get(out/'endgame.json')
cb=d/'gpt2_hybrid_394v2_7backbone/394v2_cb_hybrid_oof_logit.npy'
ct=cb.with_name(cb.name.replace('_oof','_test'))
assert checks['hashes']['cb']==[sha(cb),sha(ct)]
g=gauss(np.r_[np.load(cb).ravel(),np.load(ct).ravel()].astype(float))
assert np.allclose(np.load(ct),np.load(ct.with_name(ct.name.replace('_test_','_test_folds_'))).mean(0))
v33=next(d.glob('tabpfn4_50k_runs_415/V33*/415*oof_logit.npy'))
assert np.array_equal(np.load(v33.with_name(v33.name.replace('_oof','_test'))),np.load(v33.parent/'full699k_test_logit.npy'))
for i,j in enumerate(fold):assert np.array_equal(np.load(v33).ravel()[j],np.load(v33.parent/f'fold{i}_val_logit.npy').ravel())
q=sc(x-g,.008)
assert np.allclose(q,2*(raw('A1_live_incr_ownGreedy')-x),atol=1e-10,rtol=0)
assert np.allclose(B['anti'],.6*(steps['antiQ_step']+steps['absPFN_step']))
parts=dict(live=x,antiCb=q,extra27=B['anti'],V33=B['v33'])
a={k:t[:N] for k,t in parts.items()};b={k:t[N:] for k,t in parts.items()}
assert list(a)==list(b)
z=np.r_[sum(a.values()),sum(b.values())]
assert np.isfinite(z).all()
rep=get(out/'locked_steps.json')['D1doubleplus']
assert abs(1e5*(auc(z[:N])-auc(x[:N]))-rep['delta'])<1e-7
ids=pd.read_csv('data_raw/sample_submission.csv').id
assert np.array_equal(ids,np.arange(N,N+M))
stem='A1_27u_CB008_V33_extra27'
p=out/(stem+'.csv')
pd.DataFrame({'id':ids,'attrition':unit(z[N:])}).to_csv(p,index=False,float_format='%.14f')
csvsha=checked_csv(p,z,'')
np.savez(p.with_suffix('.npz'),fold=f,oof=z[:N],test=z[N:],**{k+'_oof':v for k,v in a.items()},**{k+'_test':v for k,v in b.items()})
r=dict(base=60784531,base_sha=h['27'],csv_sha=csvsha,npz_sha=sha(p.with_suffix('.npz')),train_columns=list(a),deploy_columns=list(b),oof=auc(z[:N]),scoreR=z[N:].std()/z[:N].std(),negative_cb_weight=-.008/(x-g)[:N].std(),metrics=rep,warning='OOF-selected, no fresh validation. #394v2 uses competition-trained OOF LLRs. No C-series inputs. Inherits 27u.',cumulative={})
for k,t in [('cb',q),('cb_extra27',q+B['anti']),('all',z-x)]:
 r['cumulative'][k]=1e5*(auc((x+t)[:N])-auc(x[:N]))
print(csvsha,r['cumulative'],r['negative_cb_weight'],r['scoreR'])
dump(stem+'.json',r)
