"""V4 numerical engine. Causal per-season testing; no live forecast is used in hindcasts."""
from datetime import date, timedelta
import numpy as np
from v3_engine import REGIONS, SPECS, DERIVED, spatial_loss, climate_scores, yearof, dateshift
TARGETS=('rain','temp','circulation')
# Separate physical predictors, grouped by meteorological role rather than variable count.
FIELD_GROUPS={
 'rain':{'flow':('Z500','MSLP','U500','V500','PV','PV_PROXY'),'moisture':('Q850','QFLUX_U','QFLUX_V'),'jet':('JET','U300','V300'),'thermal':('T850','T500','COLDADV'),'boundary':('SST',)},
 'temp':{'thermal':('T850','T2M','T700','COLDADV'),'flow':('Z500','MSLP','U850','V850'),'boundary':('SNOW','SST')},
 'circulation':{'flow':('Z500','MSLP','U500','V500','PV','PV_PROXY'),'jet':('JET','U300','V300'),'thermal':('T850',)}}
REGW={'rain':{'wide':.20,'med':.40,'levant':.40},'temp':{'wide':.15,'med':.30,'levant':.55},'circulation':{'wide':.50,'med':.30,'levant':.20}}
PRESETS={'simple':{'simple':1},'indices':{'climate':1},'physics':{'physical':1},'regime':{'physical':.65,'regime':.35},'hybrid':{'physical':.55,'regime':.20,'climate':.25},'index_physics':{'physical':.50,'simple':.50}}

def regime_features(fp):
    """Daily circulation diagnostics (not categorical regime/low tracking claims)."""
    wide,med=fp['wide'],fp['med']; lat,lon=REGIONS['wide']; z=np.asarray(wide['Z500']);
    ix=lambda x:int(np.argmin(abs(lat-x)))
    south=(z[:,ix(60)]-z[:,ix(40)])/20; north=(z[:,ix(80)]-z[:,ix(60)])/20
    blocking=(south>0)&(north<-10)
    block=[blocking[:,(lon>=a)&(lon<=b)].mean(axis=1) for a,b in [(-65,-20),(0,35),(35,65)]]
    la,lo=REGIONS['med']; zz=np.asarray(med['Z500']); p=np.asarray(med['MSLP']);
    region=(la[:,None]>=30)&(la[:,None]<=40)&(lo[None,:]>=25)&(lo[None,:]<=40)
    # Pressure minimum and trough depth relative to regional background, not a cyclone identification.
    minp=np.nanmin(np.where(region,p,np.nan),axis=(1,2)); depth=np.nanmean(p,axis=(1,2))-minp
    trough=np.nanmean(zz,axis=(1,2))-np.nanmean(np.where(region,zz,np.nan),axis=(1,2))
    j=np.asarray(wide['JET']); sector=(lon>=-60)&(lon<=40); j=np.nanmean(j[:,:,sector],axis=2); j=np.where(np.isfinite(j),j,0); jw=np.maximum(j-20,0); jetlat=np.divide(jw@lat,jw.sum(axis=1),out=np.full(len(j),np.nan),where=jw.sum(axis=1)>0)
    return np.stack([*block,minp,depth,trough,jetlat,np.max(j,axis=1)],axis=1)

def regime_losses(ref,pool):
    x=regime_features(ref); a=np.stack([regime_features(p) for p in pool]); floor=np.array([.15,.15,.15,4,3,40,4,5]); scale=np.maximum(np.nanstd(a,axis=(0,1)),floor)
    d=(a-x)/scale; dy=np.diff(a,axis=1)-np.diff(x,axis=0); ok=np.isfinite(d).mean(axis=(1,2))>=.85
    loss=.7*np.nanmean(d*d,axis=(1,2))+.3*np.nanmean((dy/scale)**2,axis=(1,2));return np.where(ok,loss,np.nan)

def finite_loss(ref, pool, ids, r,k,refyear):
    if k not in ref.get(r,{}):return None
    x=ref[r][k]; a=np.stack([pool[i].get(r,{}).get(k,np.full_like(x,np.nan,dtype=float)) for i in ids]); present=np.isfinite(a).mean(axis=(1,2,3))>(.10 if k=='SST' else .50)
    if present.sum()<max(8,.70*len(ids)):return None
    # Fit scales on sufficiently covered members; then assign a conservative penalty to missing candidates.
    l=spatial_loss(x,a[present],[yearof(i) for i,b in zip(ids,present) if b],refyear,r,k)
    if l is None or not np.isfinite(l).any():return None
    ans=np.full(len(ids),np.nan);ans[present]=l;return ans

def mjo_cost(series,issue,anchors):
    """MJO amplitude, phase (circular), and 7-day propagation; aligned release lag."""
    if not all(k in series for k in ('RMM1','RMM2')):return {}
    def vector(t):
        out=[]
        for k in ('RMM1','RMM2'):
            s=series[k];j=(date.fromisoformat(t)-date.fromisoformat(s['start'])).days
            if not 0<=j<len(s['values']) or s['values'][j] is None:return None
            out.append(float(s['values'][j]))
        return np.asarray(out)
    lag=None
    for d in range(2,16):
        a=vector(dateshift(issue,-d));b=vector(dateshift(issue,-d-7))
        if a is not None and b is not None:lag=d;break
    if lag is None:return {}
    def features(t):
        x=vector(dateshift(t,-lag));y=vector(dateshift(t,-lag-7))
        if x is None or y is None:return None
        amp=np.linalg.norm(x);old=np.linalg.norm(y);ang=np.arctan2(x[1],x[0]);prev=np.arctan2(y[1],y[0]);phase=(ang-prev+np.pi)%(2*np.pi)-np.pi
        return amp,ang,phase,min(amp,old)
    a=features(issue);out={}
    for t in anchors:
        b=features(t)
        if b is None:continue
        amp=(a[0]-b[0])**2
        # Phase and speed are downweighted for weak MJO amplitude.
        strength=min(1,a[0],b[0]);prop=min(1,a[3],b[3]);out[t]=float(.5*amp+.3*strength*(1-np.cos(a[1]-b[1]))+.2*prop*(1-np.cos(a[2]-b[2])))
    return out

def scores(ref,pool,series,issue,bases):
    ids=list(pool); out={i:{'anchor':i,'year':bases[i][0],'shift':bases[i][1],'costs':{}} for i in ids}; n=len(ids)
    climate,_=climate_scores(series,issue,ids)
    simple,_=climate_scores({k:v for k,v in series.items() if k in ('AO','NAO','PNA','NINO34','QBO30','RMM1','RMM2')},issue,ids)
    mjo=mjo_cost(series,issue,ids)
    for i,v in mjo.items():
        if climate.get(i) is not None:climate[i]=.85*climate[i]+.15*v
    try:reg=regime_losses(ref,list(pool.values()))
    except (KeyError,ValueError):reg=np.full(n,np.nan)
    fields={}; allkeys=set(k for m in FIELD_GROUPS.values() for g in m.values() for k in g)
    for r in ('wide','med','levant'):
        fields[r]={k:l for k in allkeys if (l:=finite_loss(ref,pool,ids,r,k,yearof(issue))) is not None}
    def physical(target):
        regloss=[];regweights=[]
        for r,rw in REGW[target].items():
            gl=[]
            for keys in FIELD_GROUPS[target].values():
                a=[fields[r][k] for k in keys if k in fields[r]]
                if not a:continue
                v=np.stack(a); good=np.isfinite(v); coverage=good.mean(axis=0)
                # missing values incur a penalty relative to observed losses, not a free match
                penalty=np.array([max(2.25,float(np.nanpercentile(t,75))) for t in v])[:,None]
                gl.append(np.where(coverage>=.60,np.mean(np.where(good,v,penalty),axis=0),np.nan))
            if gl:
                a=np.stack(gl);regloss.append(np.where(np.isfinite(a).mean(axis=0)>=.75,np.nanmean(a,axis=0),np.nan));regweights.append(rw)
        if len(regloss)!=len(REGW[target]):return np.full(n,np.nan)
        return np.average(np.stack(regloss),axis=0,weights=regweights)
    pl={t:physical(t) for t in TARGETS}
    polar=[v for k in ('Z10','U10') if (v:=finite_loss(ref,pool,ids,'polar',k,yearof(issue))) is not None]
    if polar:
        z=np.nanmean(np.stack(polar),axis=0)
        for t,w in [('rain',.05),('circulation',.10)]:
            pl[t]=np.where(np.isfinite(z),(1-w)*pl[t]+w*z,pl[t])
    for j,i in enumerate(ids):
        for t in TARGETS:
            raw={'simple':simple[i],'climate':climate[i],'physical':pl[t][j],'regime':reg[j]};out[i]['costs'][t]={k:float(v) if v is not None and np.isfinite(v) else None for k,v in raw.items()}
    return list(out.values())

def choose(rows,target,preset,k=10):
    weights=PRESETS[preset]; ranked=[]
    for r in rows:
        c=r['costs'][target];v=[c.get(x) for x in weights]
        if any(x is None or not np.isfinite(x) for x in v):continue
        # weak seasonal displacement penalty; one anchor per season
        d=sum(c[x]*w for x,w in weights.items())+.10*(r['shift']/7)**2
        ranked.append({'anchor':r['anchor'],'year':r['year'],'shift':r['shift'],'distance':float(np.sqrt(max(0,d)))})
    ranked.sort(key=lambda x:x['distance']); seen=set();ranked=[x for x in ranked if not (x['year'] in seen or seen.add(x['year']))][:k]
    if len(ranked)<3:return []
    d=np.array([x['distance']**2 for x in ranked]); w=np.exp(-.5*(d-d.min()));w/=w.sum()
    for r,v in zip(ranked,w):r['weight']=float(v)
    return ranked

def windows(n):return [('full',0,n)]+[(f'w{i//7+1}',i,min(i+7,n)) for i in range(0,n,7)]
def member_value(weather,anchor,target,a,b):
    try:
        x=np.asarray(weather[anchor][target],float)[a:b];area=np.repeat(np.cos(np.radians(np.arange(30,37.51,1.5))),6)
        if x.shape!=(b-a,36) or not np.isfinite(x).all():return None
        return float(np.average(x.sum(axis=0) if target=='rain' else x.mean(axis=0),weights=area))
    except (KeyError,ValueError,TypeError):return None

def distribution(rows,weather,target,a,b):
    vals=[];ww=[]
    for r in rows:
        v=member_value(weather,r['anchor'],target,a,b)
        if v is not None:vals.append(v);ww.append(r['weight'])
    if len(vals)<3 or sum(ww)<.70:return None
    return np.array(vals),np.array(ww)/sum(ww)

def climatology(rows,weather,target,a,b):
    base=sorted([r for r in rows if r['shift']==0 and member_value(weather,r['anchor'],target,a,b) is not None],key=lambda r:r['year'])[-30:]
    if len(base)<10:return []
    return [{'anchor':r['anchor'],'year':r['year'],'shift':0,'weight':1/len(base)} for r in base]

def mixed(analog,base,alpha):
    weights={}; meta={}
    for rows,w in [(analog,alpha),(base,1-alpha)]:
        if w<=0:continue
        for r in rows:weights[r['anchor']]=weights.get(r['anchor'],0)+w*r['weight'];meta[r['anchor']]=r
    return [{**meta[k],'weight':v/sum(weights.values())} for k,v in weights.items()]

def crps(v,w,y):return float(w@abs(v-y)-.5*np.sum(w[:,None]*w[None,:]*abs(v[:,None]-v[None,:])))
def summary(d):
    v,w=d;i=np.argsort(v); c=np.cumsum(w[i]); q=lambda p:float(v[i[min(np.searchsorted(c,p),len(i)-1)]]);return {'mean':float(w@v),'p10':q(.1),'p90':q(.9),'n':len(v),'effective_n':float(1/(w@w))}

def validate(cases,weather,horizon):
    """Train fixed presets + climatology shrinkage on <=2014. Test >=2015, season-balanced."""
    result={}
    for target in ('rain','temp'):
        result[target]={}
        for wid,a,b in windows(horizon):
            candidates=[('climatology',0.)]+[(p,alpha) for p in PRESETS for alpha in (.5,1.)]; records=[]
            for c in cases:
                actual=member_value(weather,c['issue'],target,a,b)
                if actual is None:continue
                eligible=[r for r in c['rows'] if member_value(weather,r['anchor'],target,a,b) is not None]; base=climatology(eligible,weather,target,a,b)
                if not base:continue
                bd=distribution(base,weather,target,a,b); threshold=float(np.median(bd[0])); preds={}
                for p,alpha in candidates:
                    rr=choose(eligible,target,p) if alpha else []
                    if alpha and not rr:continue
                    d=distribution(mixed(rr,base,alpha),weather,target,a,b)
                    if d is not None:
                        v,w=d;preds[(p,alpha)]=(float(w@v),crps(v,w,actual),float(w@(v>threshold)))
                # Common-case comparisons: avoid letting missing fields win by changing test sample.
                if len(preds)==len(candidates):records.append((c['year'],actual,float(actual>threshold),preds))
            tr=[r for r in records if r[0]<=2014]; te=[r for r in records if r[0]>=2015]
            def metrics(rows,key):
                if not rows:return None
                groups={}
                for y,o,event,p in rows:
                    f,c,prob=p[key];groups.setdefault(y,[]).append([(f-o)**2,abs(f-o),c,(prob-event)**2])
                v=np.mean([np.mean(g,axis=0) for g in groups.values()],axis=0);return dict(zip(('mse','mae','crps','brier'),map(float,v)))
            if len(set(r[0] for r in tr))<10 or len(set(r[0] for r in te))<5:
                result[target][wid]={'status':'insufficient','preset':'climatology','alpha':0.,'train_cases':len(tr),'test_cases':len(te)};continue
            # tune only on training; favor simpler / shrinkage on ties
            best=min(candidates,key=lambda k:(metrics(tr,k)['mse'],k[1],list(candidates).index(k))); base=metrics(te,('climatology',0.)); sel=metrics(te,best)
            skill=lambda k:1-sel[k]/base[k] if base[k]>1e-12 else None
            result[target][wid]={'status':'ok','preset':best[0],'alpha':best[1],'train_cases':len(tr),'test_cases':len(te),'train_seasons':len(set(r[0] for r in tr)),'test_seasons':len(set(r[0] for r in te)),'skill':skill('mse'),'brier_skill':skill('brier'),'metrics':{'climatology':base,'selected':sel,**{p:metrics(te,(p,1.)) for p in PRESETS}}}
    return result

def operational(rows,weather,validation,horizon):
    result={}
    for t in ('rain','temp'):
        result[t]={}
        for wid,a,b in windows(horizon):
            eligible=[r for r in rows if member_value(weather,r['anchor'],t,a,b) is not None];base=climatology(eligible,weather,t,a,b);v=validation[t][wid];alpha=v['alpha'];preset=v['preset']; analog=choose(eligible,t,preset) if alpha else choose(eligible,t,'hybrid');
            if not base:raise ValueError('Not enough weather climatology')
            # Operational safety: unverified/nonpositive skill -> climatology; test score is reported as diagnostic, not a new unbiased estimate of the gated policy.
            if v.get('skill') is None or v.get('skill',0)<=0 or not analog:alpha=0.
            members=mixed(analog,base,alpha);d=distribution(members,weather,t,a,b); bd=distribution(base,weather,t,a,b)
            result[t][wid]={'a':a,'b':b,'preset':preset,'alpha':alpha,'members':members,'analogs':analog,'baseline_members':base,'summary':summary(d),'baseline':summary(bd),'reason':'Positive holdout MSE skill' if alpha else 'Climatology fallback: skill/coverage not established'}
    result['circulation']={'full':{'analogs':choose(rows,'circulation','regime'),'a':0,'b':horizon,'reason':'Experimental circulation analogs; no independent Z500 forecast skill yet'}}
    return result
