import pandas as pd,numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor
d=pd.read_csv('ThermoOptima_Phase4.csv')
d=d[~d.repeat_control]
x=pd.get_dummies(d[['feed_C','vacuum_kPa','gap_C','product_fraction','route']],dtype=float)
y=d.steam_kg_h
test=d.feed_C.eq(60)
print(len(d),test.sum())
out=[]
for m in [LinearRegression(),RandomForestRegressor(n_estimators=250,random_state=42),XGBRegressor(n_jobs=2,n_estimators=200,max_depth=4,learning_rate=.06,random_state=42)]:
 m.fit(x[~test],y[~test]); pred=m.predict(x[test])
 if isinstance(m,LinearRegression):
    import json
    json.dump([m.intercept_,*m.coef_],open("linear.json","w"))
 out.append([type(m).__name__,mean_absolute_error(y[test],pred),mean_squared_error(y[test],pred)**.5,r2_score(y[test],pred)])
 print(out[-1])
 if isinstance(m,XGBRegressor):
    m.save_model('surrogate.json')
    print(dict(zip(x.columns,permutation_importance(m,x[test],y[test],random_state=42,scoring='neg_mean_absolute_error').importances_mean)))
pd.DataFrame(out,columns=['model','MAE','RMSE','R2']).to_csv('metrics.csv',index=False)
