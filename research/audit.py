from engineering import *
import pandas as pd
df=pd.read_csv("ThermoOptima_Phase5.csv")
records=[]
for i,d in df.iterrows():
 z=d.iloc[14:18].values.astype(float)
 r=run(split=z,flash=d.route=='flash',approach=d.gap_C)
 assert abs(r['steam']-d.steam_kg_h)<.002
for name in ['flash only','4m2','6m2','8m2','liquid','hybrid']:
 z={'flash only':[0]*4,'4m2':df.iloc[1,14:18],'6m2':df.iloc[2,14:18],'8m2':df.iloc[3,14:18],'liquid':df.iloc[7,14:18],'hybrid':[1,.93,0,1]}[name]
 r=run(split=np.array(z),flash=name!='liquid',hybrid=name=='hybrid',approach=8)
 print(name,*(round(float(r[k]),4) for k in ['steam','added','economy','recovered','heat','pressure']))
 if name in ['6m2','hybrid']:
    for k in ['ev','concentration','liquid','tb','ps','q','matches']:print(k,r[k])
 records.append(dict(case=name,**{k:r[k] for k in ['steam','added','economy','recovered','heat','pressure','err']}))
pd.DataFrame(records).to_csv('audit.csv',index=False)
