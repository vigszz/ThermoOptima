cp_model=3.5
import numpy as np
from scipy.optimize import least_squares
from iapws import IAPWS97 as water
F = 1000.0  # kg/h
Tin = 60.0  # assumed warm feed, °C
# Absolute pressure in MPa, ordered 1, 2, 3
pressures = [.16, .037, .008]
steam_P = .9
U = np.array([1.2, 1.5, 1.8]) # assumed kW/(m² K)
assert F>0 and steam_P>pressures[0]>pressures[1]>pressures[2]>0 and min(U)>0
N = F*.32
P = N/.48
W = F-P
def h(x,t):
    assert .30-1e-8<=x<=.50+1e-8 and 10<=t<=180
    return np.interp(x,[.30,.32,.40,.48,.50],[70,74,94,130,142])*2.326 + 3.5*(t-38)
def boil(x,p):
    normal=np.interp(x,[.30,.40,.50],[116,128,143])
    ratio=.101325/water(T=normal+273.15,x=0).P
    return water(P=p/ratio,x=0).T-273.15
from functools import lru_cache
from scipy.special import softmax
@lru_cache(maxsize=8192)
def pair(p):
    liquid=water(P=p,x=0)
    return liquid.T-273.15,liquid.h
@lru_cache(maxsize=8192)
def live(T):
    g=water(T=T+273.15,x=1)
    return g.P,g.h-water(T=T+273.15,x=0).h
def lm(a,b):
    return a if abs(a-b)<1e-8 else (a-b)/np.log(a/b)
def run(product=0.,condensate=0.,target=.48,feedT=60.,approach=10.,returnT=100.,u_pre=.65,flash=False,vacuum_kpa=8,hybrid=False,split=None,quick=False,area=(5.,4.4667830552218435,3.3999999999987924)):
    assert not (flash and condensate)
    assert not hybrid or flash
    assert .48<=target<=.50 and 0<=min(product,condensate)<=max(product,condensate)<=1
    prod=N/target
    def calc(z,details=False):
        ev=(F-prod)*softmax(np.r_[z[:2],0])
        flow=np.array([prod,prod+ev[0],F-ev[2]])
        x=N/flow
        ps=np.r_[z[2:4],vacuum_kpa/1000]
        ts,s=z[4:]
        sp,dh=live(ts)
        pure,hl=np.array([pair(p) for p in ps]).T
        tb=np.array([boil(a,p) for a,p in zip(x,ps)])
        gap=np.r_[ts,pure[:2]]-tb
        hv=np.array([(_Region2(b+273.15,p)["h"] if quick else water(P=p,T=b+273.15).h) for p,b in zip(ps,tb)])
        H=flow*np.array([h(a,b) for a,b in zip(x,tb)])
        raw=(H+ev*hv-np.r_[H[1:],F*h(.32,feedT)])/3600
        cold=tb[1:].copy()
        cc=flow[1:]*cp_model/3600
        recovery=np.zeros(3)
        matches=[]
        streams=[('Product',tb[0],65.,prod*cp_model/3600,product),
                 ('Condensate',ts,returnT,s*4.2/3600,condensate)]
        if hybrid:
            frac=(pair(sp)[1]-hl[0])/(water(P=ps[0],x=1).h-hl[0])
            streams[1]=('Condensate',pure[0],returnT,s*(1-frac)*4.2/3600,1.)
        for name,hot,floor,ch,fraction in streams:
            for i in range(2):
                lift=hot-cold[i]-approach
                cap=max(0,min(ch*(hot-floor),min(cc[i],ch)*lift,cc[i]*(tb[i]-3-cold[i])))
                duty=(fraction if split is None else split[i+(2 if name=="Condensate" else 0)])*cap
                if duty<=1e-9: continue
                ho=hot-duty/ch
                co=cold[i]+duty/cc[i]
                a,b=hot-co,ho-cold[i]
                assert min(a,b)>=approach-1e-7 and ho>=floor-1e-7
                matches.append((name,i+1,hot,ho,cold[i],co,duty,duty/(u_pre*lm(a,b))))
                recovery[i]+=duty
                cold[i]=co
                hot=ho
        flash_kw=s*(pair(sp)[1]-hl[0])/3600 if flash else 0.
        recovery[1]+=flash_kw
        q=raw-recovery
        err=np.r_[q-U*area*gap,q[1:]-ev[:2]*(hv[:2]-hl[:2])/3600,q[0]-s*dh/3600]
        if not details:return err
        assert min(gap)>0 and min(q)>0 and max(abs(err))<1e-5
        assert np.allclose(flow*x,N) and np.allclose(flow+ev,np.r_[flow[1:],F])
        residual=(F*h(.32,feedT)+s*dh-H[0]-ev[:2]@hl[:2]-ev[2]*hv[2])/3600+sum(recovery)
        assert abs(residual)<1e-4
        return dict(ev=ev,concentration=x,liquid=flow,q=q,steam=s,economy=sum(ev)/s,ratio=s/N,added=sum(r[-1] for r in matches),
                    recovered=sum(recovery),matches=matches,pressure=sp,tb=tb,ps=ps,
                    streams=streams,cc=cc,err=residual,heat=s*dh/3600)
    if quick:
        z=root(calc,[.12,0,.16,.037,172,180],tol=1e-8).x
        assert .085<=z[2]<=.24 and .017<=z[3]<=.07 and 125<=z[4]<=205
        return calc(z,True)
    fit=least_squares(calc,[.5,0,.16,.037,175,265],x_scale='jac',
         bounds=([-5,-5,.085,.017,125,60],[5,5,.24,.070,205,450]),gtol=1e-10)
    if max(abs(fit.fun))>1e-5:raise ValueError("No balanced solution in study range")
    return calc(fit.x,True)

from fastapi import FastAPI, Query, Response, HTTPException
from typing import Literal
from scipy.optimize import brentq
app=FastAPI(title="ThermoOptima",docs_url=None,redoc_url=None,openapi_url=None)
@app.get('/api/engine')
@app.get('/')
def engine(response:Response, mode:Literal['health','simulate','optimize']='optimize',
           feed:float=Query(60,ge=40,le=80), vacuum:float=Query(8,ge=6,le=10),
           cap:float=Query(6,ge=1,le=8),fraction:float=Query(1,ge=0,le=1)):
    response.headers['Cache-Control']='private, no-store'
    if mode=='health':return {'status':'ready','version':'1.0'}
    results={}
    def simulate(f):
        if f not in results:
            r=run(feedT=feed,vacuum_kpa=vacuum,flash=True,approach=8,split=[.9182303965710605*f,f,0,0])
            if abs(r['err'])>1e-4 or not np.isfinite(r['steam']) or min(r['ev'])<=0:
                raise ValueError
            results[f]=r
        return results[f]
    try:
        base=simulate(0)
        scale=fraction
        if mode=='optimize':
            scale=1.
            if simulate(1)['added']>cap:
                scale=brentq(lambda x:simulate(x)['added']-cap+1e-5,0,1,xtol=1e-8,maxiter=22)
            simulate(scale)
            scale=min((f for f,r in results.items() if r['added']<=cap),key=lambda f:results[f]['steam'])
        r=simulate(scale)
        return dict(feed=feed,vacuum=vacuum,scale=float(scale),baseline=float(base['steam']),
          steam=float(r['steam']),economy=float(r['economy']),area=float(r['added']),
          saving=float(100*(1-r['steam']/base['steam'])),heat=float(r['recovered']),
          pressure=float(r['pressure']),boiling=r['tb'].tolist(),concentrations=(100*r['concentration']).tolist(),
          evaluations=len(results),mode=mode)
    except (AssertionError,ValueError,NotImplementedError,RuntimeError,OverflowError):
        raise HTTPException(422,'No verified solution. Try the reference settings.')
