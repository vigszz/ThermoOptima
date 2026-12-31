import engineering as e
import pandas as pd,numpy as np
from scipy.optimize import minimize,root
from iapws.iapws97 import _Region2
from functools import lru_cache
e.root=root
e._Region2=_Region2
a=e.area.copy()
d=pd.read_csv('ThermoOptima_Phase5.csv')
def calc(z,quick=True):
 e.area=np.r_[z[:2],a.sum()-sum(z[:2])]
 try:
    return e.run(split=list(z[2:])+[0,0],flash=len(z)==4,approach=8,quick=quick)
 finally:e.area=a
@lru_cache(None)
def score(z):
 try:
    r=calc(np.array(z))
    return r['steam'],r['added'],r['pressure'],max(r['tb'])
 except (AssertionError,ValueError,NotImplementedError):return 500,50,2,300
for i in [2,7]:
 n=2 if i==2 else 4
 cap=6 if n==2 else 8
 z=np.r_[a[:2],d.iloc[i,14:14+n].to_numpy(float)]
 def slack(z):
    S,A,p,t=score(tuple(z))
    return [cap-.001-A,.95-p,165-t,a.sum()-sum(z[:2])-1.4,3.4-a.sum()+sum(z[:2])]
 fit=minimize(lambda z:score(tuple(z))[0],z,method='SLSQP',bounds=[(5,8),(3,5.5)]+[(0,1)]*n,constraints={'type':'ineq','fun':slack},options={'eps':1e-4,'ftol':.0001,'maxiter':30})
 r=calc(fit.x,False)
 print(fit.success,fit.x,r['steam'],r['added'],r['pressure'],r['tb'],slack(fit.x))
 print(r["ev"],r["ps"],r["concentration"],r["matches"], r["recovered"],r["heat"])
 assert fit.success and r["added"]<cap
 import json
 json.dump({"areas":[*fit.x[:2],a.sum()-sum(fit.x[:2])],"split":list(fit.x[2:])+[0]*(4-n),"steam":r["steam"],"area":r["added"],"recovered":r["recovered"],"heat":r["heat"],"P":r["pressure"]},open(f"design{i}.json","w"))
