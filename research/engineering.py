cp_model=3.5
import sys, subprocess, importlib.util
if importlib.util.find_spec("iapws") is None:
    subprocess.check_call([sys.executable,"-m","pip","install","-q","iapws"])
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
print(f"kg/h   NaOH {N:.2f}   Product {P:.2f}   Water removed {W:.2f}")
def h(x,t):
    assert .30-1e-8<=x<=.50+1e-8 and 10<=t<=180
    return np.interp(x,[.30,.32,.40,.48,.50],[70,74,94,130,142])*2.326 + 3.5*(t-38)
def boil(x,p):
    normal=np.interp(x,[.30,.40,.50],[116,128,143])
    ratio=.101325/water(T=normal+273.15,x=0).P
    return water(P=p/ratio,x=0).T-273.15
sat=np.array([water(P=p,x=0).T-273.15 for p in pressures])
cond=np.array([water(P=p,x=0).h for p in pressures])
steam=water(P=steam_P,x=1)
latent=steam.h-water(P=steam_P,x=0).h
hot=np.r_[steam.T-273.15,sat[:2]]
print("Pure-water boiling points °C, effects 1 to 3",sat.round(2))
print("Fresh steam heat released, kJ/kg",round(latent,1))
def solve(temp):
    def stage(z):
        weights=np.exp(np.r_[z,0.])
        v=W*weights/weights.sum()
        out=np.array([P,P+v[0],F-v[2]])
        x=N/out
        t=np.array([boil(a,p) for a,p in zip(x,pressures)])
        hv=np.array([water(P=p,T=b+273.15).h for p,b in zip(pressures,t)])
        energy=out*np.array([h(a,b) for a,b in zip(x,t)])
        q=(energy+v*hv-np.r_[energy[1:],F*h(.32,temp)])/3600
        released=v*(hv-cond)/3600
        return v,out,x,t,hv,q,released
    def error(z):
        *_,q,released=stage(z)
        return (q[1:]-released[:2])*1000/F
    fit=least_squares(error,np.log([95/111,127/111]),bounds=(-8,8),gtol=1e-10)
    if not fit.success or max(abs(error(fit.x)))>1e-6:
        raise ValueError("Heat mismatch. Review the inputs.")
    return stage(fit.x)
v,out,x,t,hv,q,released=solve(Tin)
print("Effect    In kg/h   Out kg/h   Water kg/h   NaOH %   Boil °C   Rise °C   Heat kW")
for i in [2,1,0]:
    print(f"{i+1:4} {out[i]+v[i]:12.2f} {out[i]:10.2f} {v[i]:12.2f} {100*x[i]:8.2f} {t[i]:9.2f} {t[i]-sat[i]:9.2f} {q[i]:9.2f}")
gap=hot-t
assert min(gap)>0 and min(q)>0, "Insufficient heating temperature or invalid duty"
area=q/(U*gap)
for i in range(3):
    print(f"Effect {i+1}   gap {gap[i]:.2f} K   estimated area {area[i]:.2f} m²")
print(f"Total estimated heating surface {area.sum():.2f} m²")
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
def run(product=0.,condensate=0.,target=.48,feedT=60.,approach=10.,returnT=100.,u_pre=.65,flash=False,vacuum_kpa=8,hybrid=False,split=None,quick=False):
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
baseline=run()
assert abs(baseline['steam']-277.43)<.02
print('Original case reproduced',round(baseline['steam'],2))