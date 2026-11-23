import numpy as np, sys, json
from examples import *
from zubov_kernel import *
k=sys.argv[1]; n=int(sys.argv[2])
dts=[float(v) for v in sys.argv[3].split(',')]; alphas=[float(v) for v in sys.argv[4].split(',')]; degs=[int(v) for v in sys.argv[5].split(',')]
E=EXAMPLES[k]; a=E['a']; rng=np.random.default_rng(12345)
Xtr=E['sampler'](rng,n); Xv=E['sampler'](rng,2000)
Lv=E['label'](Xv) if 'label' in E else converges(E['f'],Xv,T=100,h=0.02,tol=1e-2)
res=[]
for dt in dts:
    Y,I0,I1=snapshot_integrals(E['f'],Xtr,dt)
    for alpha in alphas:
        eta=1-np.exp(-alpha*I0)
        for deg in degs:
            for H in [10,25,50,100]:
                m=EDMDZubov(deg,a,n_iter=max(1,int(round(H/dt)))).fit(Xtr,Y,eta); z=m.predict(Xv)
                if not np.all(np.isfinite(z)): continue
                thr=select_threshold(z,Lv); ba=rates(z,Lv,thr)[2]
                res.append((ba,dt,alpha,deg,H,m.rhoM))
res.sort(reverse=True)
for r in res[:5]: print('BA %.3f dt %g alpha %g deg %d horizon %g rhoM %.3f'%r, flush=True)
json.dump(res,open(f'tuneEDMD_{k}_{n}.json','w'))
