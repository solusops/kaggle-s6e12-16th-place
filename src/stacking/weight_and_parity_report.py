"""Test a fixed residual scale on both substrates. No labels used to form the steps."""
from screen import *
segments=fold+[np.arange(N,N+M)]
peers=['shared','tab','GPT','token','GLM380','seq']
def gate(z,H,name,kind='raw',committee=peers):
    u=np.empty(len(z))
    for j in segments:
        x=z[j]
        e=H[name][j]-x
        mat=np.column_stack([H[n][j] for n in committee])
        m=mat-x[:,None]
        spread=m.std(1)
        if kind=='rank':spread=unit(spread)
        if kind=='other':spread=np.delete(mat,peers.index('shared' if name=='V19' else name),axis=1).std(1)
        if kind=='alone':spread=abs(e)
        if kind=='trim':spread=np.minimum(spread,np.quantile(spread,.95))
        g=residual(-e*spread,e)
        if kind=='pure':
            a=np.column_stack([np.ones(len(e)),x,x*x,x**3,e,m,e*x,e*x*x])
            g-=a@np.linalg.lstsq(a,g,rcond=None)[0]
        u[j]=g
    return .010*u/u[:N].std()
def report(z,h):
    a=z[:N];b=a+h[:N]
    q=paired(a,b)
    q['fold']=((scores(b)-scores(a))[1:]*1e5).tolist()
    q['reverse']=(auc(a-h[:N])-auc(a))*1e5
    q['auc']=auc(b)
    q['sdR']=h[N:].std()/h[:N].std()
    r=unit(z[N:]+h[N:])-unit(z[N:])
    o=unit(b)-unit(a)
    q.update(sp_test=1-6*r.var(),sp_oof=1-6*o.var(),rankR=r.std()/o.std(),med95=np.percentile(abs(r)*M,[50,95]).tolist())
    return q
def run():
    H,C=tools()
    for k in ['A1','A2']:
        B=latest(k)
        report_all={}
        for base in ['rebuilt','base','frozen']:
            z=B[base];steps={}
            rs=report_all[base]={}
            for name in ['V19','GPT','ft','shared','V1','V2','ICL','token','tab','GLM380','383','seq']:
                ds=H[name]
                rs['sp_'+name]=[corr(unit(v),unit(w)) for v,w in [(ds[:N],z[:N]),(ds[N:],z[N:])]]
            for name in ['V19','GPT','ft']:steps[name]=gate(z,H,name)
            steps['joint']=(steps['V19']+steps['GPT']+steps['ft'])/3
            if base=='rebuilt':
                for kind in ['pure','trim','other','alone','rank']:
                    steps[kind]=gate(z,H,'V19',kind)
                for n in ['V1','V2','ICL']:steps[n]=gate(z,H,n,committee=['tab','GPT','token','GLM380','seq'])
            for n,h in steps.items():
                guard()
                row=rs[n]=report(z,h)
                print(k,base,n,np.round([row['delta'],row['paired_se'],*row['fold'],row['reverse'],row['rankR']],2),flush=True)
                save('gate_'+k,report_all)
if __name__=='__main__':run()
