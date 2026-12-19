"""Point-in-time challenger experiments. Offline only. No active plugin model is changed."""
import argparse, hashlib, json, os, platform, warnings
from itertools import permutations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax, logsumexp
from scipy import __version__ as scipy_version

VERSION = "research-1.1.0"
FEATURES = "speed peak trend volatility early late days_off career_starts surface_fit distance_fit gate weight age form class_change workout trainer_rate jockey_rate pair_rate familiarity margin trouble".split()
FACTS = "race horse program track jurisdiction discipline post cutoff observed collected odds source field surface metres race_class".split()
RESULT = "race horse off finish official_at result_source event".split()
def require(cond, msg):
    if not cond:
        raise ValueError(msg)

def timestamp(s):
    require(s.str.match(r'.*T.*(Z|[+-]\d\d:\d\d)$').all(), "UTC offset missing")
    return pd.to_datetime(s, utc=True, format="ISO8601", errors="raise")

def load(features, results):
    def read(p):
        return pd.read_json(p, lines=True, dtype=False, convert_dates=False).astype(str) if str(p).endswith('.jsonl') else pd.read_csv(p, dtype=str, keep_default_na=False)
    c, y = read(features), read(results)
    for frame, keys, allow in [(c, FACTS, FACTS+FEATURES+['published']), (y, RESULT, RESULT)]:
        require(set(keys)<=set(frame.columns)<=set(allow), "Check required fields and remove unapproved columns")
        require(frame[keys].apply(lambda s:s.str.strip().ne('').all()).all(), "Required field missing")
        require(not frame.duplicated(['race','horse']).any(), "Duplicate runner or result")
    require(not c.duplicated(['race','program']).any(), "Duplicate program")
    z=c.merge(y,on=['race','horse'],how='outer',validate='one_to_one',indicator=True)
    require((z._merge=='both').all(), "Starter lists differ")
    for k in ['post','cutoff','observed','collected','off','official_at']:
        z[k]=timestamp(z[k])
    if 'published' in z:
        m=z.published.ne('')
        if m.any():
            require((timestamp(z.loc[m,'published'])<=z.loc[m,'collected']).all(), "Publication too late")
    require(((z.observed<=z.collected)&(z.collected<=z.cutoff)&(z.cutoff<z.post)&(z.cutoff<z.off)&(z.off<=z.official_at)&(z.official_at<=pd.Timestamp.now('UTC'))).all(),"Time leakage")
    for k in ('odds','metres','finish','field'):
        z[k]=pd.to_numeric(z[k],errors='raise')
        require(np.isfinite(z[k]).all(),"Nonfinite "+k)
    require((z.odds>1).all() and (z.metres>0).all(), "Use decimal gross win quotes and positive distance")
    require(z.discipline.nunique()==z.jurisdiction.nunique()==1,"Separate jurisdictions and disciplines")
    require((z.event=='standard').all(),"Log exceptions separately and use the predeclared standard-race cohort")
    z=z.sort_values(['cutoff','race','program']).reset_index(drop=True)
    g=z.groupby('race',sort=False)
    require(g[['post','off','cutoff','observed','official_at','track','surface','race_class','field','metres']].nunique().eq(1).all().all(),"Inconsistent race metadata")
    require((g.horse.transform('size')==z.field).all() and z.field.between(3,32).all(),"Incomplete field")
    require((z.finish%1==0).all() and ((z.finish>=1)&(z.finish<=z.field)).all() and not z.duplicated(['race','finish']).any(),"Nonstandard finishes")
    feat=[k for k in FEATURES if k in z]
    require(len(feat)>0,"No candidate features")
    for k in feat:
        z[k]=pd.to_numeric(z[k].replace('',np.nan),errors='raise')
        require(not np.isinf(z[k]).any(),"Infinite feature")
    # Race-relative quantities are available at the cutoff for the entire field.
    if 'early' in feat:
        z['pressure']=z.early*g.early.transform('max')
        feat.append('pressure')
    if 'career_starts' in feat:
        z['debut']=z.career_starts.eq(0).astype(float)
        feat.append('debut')
    for k in list(feat):
        z[k+'_rel']=z[k]-g[k].transform('mean')
        feat.append(k+'_rel')
    return z,feat

def pieces(values,counts):
    return np.split(values,np.cumsum(counts)[:-1])

def design(train,target,features):
    x=train[features].astype(float)
    center=x.median().fillna(0)
    scale=x.std().replace(0,1).fillna(1)
    def build(df):
        m=df[features].astype(float)
        return np.column_stack([((m.fillna(center)-center)/scale).clip(-10,10),m.isna().astype(float)])
    return build(train),build(target)

def estimators(train,target,features,trees):
    x,t=design(train,target,features)
    n=train.groupby('race',sort=False).size().to_numpy()
    gid=np.repeat(np.arange(len(n)),n)
    starts=np.r_[0,n.cumsum()[:-1]]
    wins=(train.finish==1).to_numpy(dtype=float)
    def loss(beta):
        v=x@beta
        peaks=np.maximum.reduceat(v,starts)
        ex=np.exp(v-peaks[gid])
        sums=np.add.reduceat(ex,starts)
        prob=ex/sums[gid]
        return (np.sum(peaks+np.log(sums))-wins@v+.5*beta@beta, x.T@(prob-wins)+beta)
    sol=minimize(loss,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':400})
    require(sol.success,sol.message)
    scores={'equal':np.zeros(len(t)), 'market':-np.log(target.odds.to_numpy()), 'clogit':t@sol.x}
    versions={}
    if trees:
        import catboost,lightgbm,xgboost
        versions={m.__name__:m.__version__ for m in (catboost,lightgbm,xgboost)}
        grade=np.maximum(4-train.finish.to_numpy(dtype=int),0)
        common=dict(n_estimators=80,learning_rate=.045,max_depth=4,random_state=42,n_jobs=1)
        models=[
          ('catboost',catboost.CatBoostRanker(iterations=80,learning_rate=.045,depth=4,random_seed=42,verbose=False,thread_count=1,loss_function='YetiRank',allow_writing_files=False),dict(group_id=gid)),
          ('lightgbm',lightgbm.LGBMRanker(objective='lambdarank',verbosity=-1,**common),dict(group=n)),
          ('xgboost',xgboost.XGBRanker(objective='rank:ndcg',**common),dict(qid=gid))]
        for name,model,kw in models:
            model.fit(x,grade,**kw)
            scores[name]=np.asarray(model.predict(t))
    return scores,versions

def stage_loss(v,order,step,power):
    a=power*v
    return logsumexp(np.delete(a,order[:step]))-a[order[step]]
def objective(scores,truth,step=0,power=1):
    return np.mean([stage_loss(v,r,step,power) for v,r in zip(scores,truth)])
def temperature(scores,truth,step):
    return minimize_scalar(lambda a:objective(scores,truth,step,a),bounds=(.001,12),method='bounded').x
def mix(vs,w):
    return [np.log(np.maximum(np.sum([wi*softmax(x) for wi,x in zip(w,race)],axis=0),1e-200)) for race in zip(*vs)]
def joint(v,b):
    '''Exact ordered support, proportional or position-specific powers.'''
    p,q,r=(softmax(v*x) for x in [1,*b])
    i,j,k=np.array(list(permutations(range(len(v)),3))).T
    # Sum the remaining weights directly to avoid cancellation.
    mask=np.arange(len(v))
    d2=np.array([q[mask!=a].sum() for a in mask])
    d3=np.array([[r[(mask!=a)&(mask!=c)].sum() for c in mask] for a in mask])
    mass=p[i]*q[j]/d2[i]*r[k]/d3[i,j]
    require(np.isclose(mass.sum(),1.),'Incoherent joint probabilities')
    pos=np.stack([np.bincount(col,weights=mass,minlength=len(v)) for col in [i,j,k]])
    require(np.allclose(pos.sum(axis=1),1) and (pos.sum(axis=0)<1+1e-9).all(),'Incoherent marginals')
    return pos,np.array([i,j,k])[:,mass.argmax()],mass.max()
def experiment(z,feat,trees=False,final=False):
    # Four disjoint windows. Every race belongs to the date of its forecast cutoff.
    dates=z.cutoff.dt.floor('D')
    days=dates.unique()
    require(len(days)>=20,'Need at least 20 distinct forecast dates to form four windows')
    edges=[days[int(len(days)*u)] for u in (.55,.70,.85)]
    group=np.searchsorted(np.array([x.value for x in edges]),dates.astype('int64'),side='right')
    frames=[z[group==i].copy() for i in range(4)]
    for train,later in zip(frames,frames[1:]):
        require(train.official_at.max()<later.cutoff.min(),'Earlier race outcome not yet available at next window. Add an embargo gap.')
    frames=frames if final else frames[:3]
    train,cal,select=frames[:3]
    target=pd.concat(frames[1:])
    raw,versions=estimators(train,target,feat,trees)
    counts=target.groupby('race',sort=False).size().to_numpy()
    truth=[np.argsort(f)[:3] for f in pieces(target.finish.to_numpy(),counts)]
    a=cal.race.nunique()
    b=a+select.race.nunique()
    models={}
    scales={}
    for name,v in raw.items():
        raw_groups=pieces(v,counts)
        if name in ('market','equal'):
            models[name]=raw_groups
            if name=='equal':continue
            name='tempered_market'
        scales[name]=temperature(raw_groups[:a],truth[:a],0)
        models[name]=[np.clip((x-x.max())*scales[name],-45,0) for x in raw_groups]
    # Fit simplex mixture on strictly later predictions than the base model training.
    parts=[models[k] for k in models]
    def combine(w):
        return objective(mix([part[:a] for part in parts],w),truth[:a])
    sol=minimize(combine,np.full(len(parts),1/len(parts)),method='SLSQP',bounds=[(0,1)]*len(parts),constraints={'type':'eq','fun':lambda w:w.sum()-1})
    require(sol.success,sol.message)
    weights=dict(zip(models,sol.x.tolist()))
    models['blend']=mix(parts,sol.x)
    def measure(v,lo,hi):
        return float(objective(v[lo:hi],truth[lo:hi]))
    validation={k:measure(v,a,b) for k,v in models.items()}
    best=min(validation,key=validation.get)
    if best=='blend' and validation[best]>=min(v for k,v in validation.items() if k!='blend')-1e-6:
        best=min((k for k in validation if k!='blend'),key=validation.get)
    v=models[best]
    exponents=[]
    for step in (1,2):
        p=temperature(v[:a],truth[:a],step)
        f=lambda c:objective(v[a:b],truth[a:b],step,c)
        exponents.append(float(p) if f(p)<f(1)-1e-6 else 1.)
    report={'version':VERSION,'python':platform.python_version(),'packages':dict(versions,numpy=np.__version__,scipy=scipy_version,pandas=pd.__version__),
      'cohort':[z.jurisdiction.iloc[0],z.discipline.iloc[0]],'variables':feat,'window_starts_utc':[str(x) for x in edges],
      'race_counts':[len(train.race.unique()),a,b-a,int(z.loc[group==3,'race'].nunique())],
      'calibration_scales':scales,'candidate_weights':weights,'validation_win_loss':validation,'selected':best,
      'position_powers':exponents,'holdout_opened':final,'live_authorization':False}
    if not final:return report
    rng=np.random.default_rng(42)
    out=[]
    meta=frames[-1].drop_duplicates('race')
    for j,o in enumerate(truth[b:],b):
        row=meta.iloc[j-b]
        pos,top,pmax=joint(v[j],exponents)
        win=np.argsort(-v[j],kind='stable')
        g=np.zeros(len(win))
        g[o]=[7,3,1]
        discounts=1/np.log2([2,3,4])
        out.append(dict(race=row.race,track=row.track,surface=row.surface,year=int(row.cutoff.year),field=int(row.field),metres=float(row.metres),race_class=row.race_class,
          win=int(win[0]==o[0]),coverage=int(o[0] in win[:3]),overlap=len(set(win[:3])&set(o))/3,
          exacta=int(np.array_equal(win[:2],o[:2])),trifecta=int(np.array_equal(top,o)),ndcg=float(g[win[:3]]@discounts/(g[o]@discounts)),best_order_probability=float(pmax),
          log_loss=stage_loss(v[j],o,0,1),market_loss=stage_loss(models['market'][j],o,0,1),
          brier=float(np.sum(pos[0]**2)-2*pos[0,o[0]]+1),joint_loss=sum(stage_loss(v[j],o,t,p) for t,p in enumerate([1]+exponents)),
          harville_loss=sum(stage_loss(v[j],o,t,1) for t in range(3))))
    d=pd.DataFrame(out)
    diff=(d.log_loss-d.market_loss).to_numpy()
    report['final_metrics']=d.loc[:,'win':].mean().to_dict()
    report['paired_loss_delta']=float(diff.mean())
    report['paired_95_interval']=np.quantile([rng.choice(diff,len(diff)).mean() for _ in range(1000)],[.025,.975]).tolist() if len(diff)>=20 else None
    report['per_race']=out
    return report
def main():
    p=argparse.ArgumentParser()
    p.add_argument('cards');p.add_argument('outcomes');p.add_argument('output')
    p.add_argument('--trees',action='store_true');p.add_argument('--final',action='store_true')
    a=p.parse_args()
    require(not Path(a.output).exists(),'Choose a fresh report path')
    z,cols=load(a.cards,a.outcomes)
    digest=hashlib.sha256(Path(a.cards).read_bytes()+b'\0'+Path(a.outcomes).read_bytes()).hexdigest()
    if a.final:
        require(z.race.nunique()>=1000,'Engineering guardrail for opening a real final holdout is 1,000 races.')
        days=z.cutoff.dt.floor('D').unique()
        ids=sorted(z[z.cutoff>=days[int(len(days)*.85)]].race.unique())
        lock=Path(a.outcomes).parent/('.equine-holdout-'+hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        with lock.open('x') as f:f.write(digest)
    result=experiment(z,cols,a.trees,a.final)
    result['input_sha256']=digest
    with open(a.output,'x') as f:json.dump(result,f,allow_nan=False,indent=2)
if __name__=='__main__':main()
