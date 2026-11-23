import numpy as np, time, sys, json
from examples import *
from zubov_kernel import *
k=sys.argv[1]; n=int(sys.argv[2])
dts=[float(v) for v in sys.argv[3].split(',')]; alphas=[float(v) for v in sys.argv[4].split(',')]; sms=[float(v) for v in sys.argv[5].split(',')]
E=EXAMPLES[k]; a=E['a']; rng=np.random.default_rng(12345)
Xtr=E['sampler'](rng,n); Xv=E['sampler'](rng,2000)
Lv=E['label'](Xv) if 'label' in E else converges(E['f'],Xv,T=100,h=0.02,tol=1e-2)
res=[]
for dt in dts:
    Y,I0,I1=snapshot_integrals(E['f'],Xtr,dt)
    for alpha in alphas:
        eta,etap=1-np.exp(-alpha*I0),1-np.exp(-alpha*I1)
        for sm in sms:
            m=KernelZubov(sm*a,1e-6).fit(Xtr,Y,eta,etap); z=m.predict(Xv)
            thr=select_threshold(z,Lv); ba=rates(z,Lv,thr)[2]
            res.append((ba,dt,alpha,sm,m.rhoA,str(m.kbar_used)))
res.sort(reverse=True)
for r in res[:8]: print('BA %.3f dt %g alpha %g sig %.2fa rhoA %.3f kbar %s'%r, flush=True)
json.dump(res,open(f'tune_{k}_{n}.json','w'))
