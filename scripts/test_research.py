"""Fictional plumbing tests only. No derived parameter may be used for a real race."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys, json
import numpy as np
import pandas as pd
from research import load, experiment, joint
rng=np.random.default_rng(100)
def sample(n=80):
    pre=[]; post=[]
    for day in range(n):
        t=pd.Timestamp("2024-01-01T14:00:00Z")+pd.Timedelta(days=day)
        def at(minutes):return (t+pd.Timedelta(minutes=minutes)).isoformat()
        scores=rng.normal(size=5)
        finish=(-scores+rng.normal(size=5)).argsort().argsort()+1
        for j in range(5):
            pre.append(dict(race='fake'+str(day),horse='horse'+str(j),program=str(j+1),track='Example',discipline='simulation',jurisdiction='fictional',observed=at(-3),collected=at(-2),cutoff=at(-1),post=at(0),source='synthetic',odds=1+np.exp(-scores[j]+rng.normal()),field=5,metres=1200,surface='test',race_class='fixture',speed=scores[j] if j!=2 else None,early=rng.normal(),career_starts=j))
            post.append(dict(race='fake'+str(day),horse='horse'+str(j),finish=finish[j],off=at(1),official_at=at(15),result_source='test',event='standard'))
    return pd.DataFrame(pre),pd.DataFrame(post)

with TemporaryDirectory() as folder:
    a,b=Path(folder)/'pre.csv',Path(folder)/'post.csv'
    x,y=sample()
    x.to_csv(a,index=False);y.to_csv(b,index=False)
    z,f=load(a,b)
    trees='--trees' in sys.argv
    r=experiment(z,f,trees,True)
    assert r['race_counts']==[44,12,12,12]
    assert r['live_authorization'] is False
    assert sum(r['candidate_weights'].values())>0.99999
    assert json.dumps(r,allow_nan=False)
    if trees:assert all(k in r['validation_win_loss'] for k in ('catboost','lightgbm','xgboost'))
    # Wipe out predictive patterns in the final period and verify that selection and calibration are unchanged.
    z.loc[z.race.isin(['fake'+str(i) for i in range(68,80)]),'finish']=6-z.finish
    s=experiment(z,f,trees,False)
    for k in ['selected','position_powers','validation_win_loss','candidate_weights']:
        assert r[k]==s[k]
    for bad in [x.assign(observed=x.post),x.assign(finish=1),pd.concat([x,x.iloc[[1]]]),x.iloc[:-1],x.assign(post='2024-01-01T12:00')]:
        bad.to_csv(a,index=False)
        try:load(a,b)
        except ValueError:pass
        else:raise AssertionError('Invalid data accepted')
    pos,indices,p=joint(np.zeros(5),[1,1])
    assert abs(p-1/60)<1e-9 and np.allclose(pos,.2) and len(set(indices))==3
    print('PASS | fictional data only | model paths, holdout isolation, five input checks and exact orders')
