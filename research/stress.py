import engineering as e
import json,numpy as np
from scipy.optimize import brentq
d=json.load(open('design2.json'))
e.area=np.array(d['areas'])
def sim(z,**kw):return e.run(split=z,flash=True,approach=8,**kw)
base=sim(d['split'])
print('Matched surface flash alone',sim([0]*4)['steam'])
for newU in [.45,.55,.65]:
    def same(z):
        r=sim(z,u_pre=newU)
        return max(m[-1]/b[-1] for m,b in zip(r['matches'],base['matches']))
    z=np.array(d['split'])
    k=brentq(lambda k:same(z*k)-1,.1,1) if newU<.65 else 1
    print(newU,k,sim(z*k,u_pre=newU)['steam'])
for cp in [3.3,3.7]:
    original=e.h
    e.h=lambda x,t:original(x,t)+(cp-3.5)*(t-38)
    # Keep exchanger and enthalpy heat capacities consistent via module constant.
    e.cp_model=cp
    r=sim(d['split'])
    print('Resized cp',cp,r['steam'],r['added'])
    e.h=original
e.cp_model=3.5
