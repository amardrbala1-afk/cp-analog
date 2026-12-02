"""CP-ANALOG physical and climate primitives. No network, no simulated observations in operational path."""
import numpy as np
from datetime import date, timedelta
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning, message='Mean of empty slice')
REGIONS={'wide':(np.arange(20,81,5),np.arange(-80,81,5)), 'med':(np.arange(26,49,2),np.arange(12,53,2)), 'levant':(np.arange(30,37.51,1.5),np.arange(33,40.51,1.5)), 'polar':(np.arange(30,81,10),np.arange(-180,180,10))}
REGION_WEIGHTS={'wide':.25,'med':.30,'levant':.35,'polar':.10}
SPECS={'Z500':('geopotential',500,9.80665,100,'circulation'), 'T850':('temperature',850,1,3,'thermal'), 'U300':('u_component_of_wind',300,1,8,'jet'), 'V300':('v_component_of_wind',300,1,8,'jet'), 'U850':('u_component_of_wind',850,1,5,'moisture'), 'V850':('v_component_of_wind',850,1,5,'moisture'), 'Q850':('specific_humidity',850,1,.001,'moisture'), 'U500':('u_component_of_wind',500,1,6,'circulation'), 'V500':('v_component_of_wind',500,1,6,'circulation'), 'T500':('temperature',500,1,3,'thermal'), 'T700':('temperature',700,1,3,'thermal'), 'MSLP':('mean_sea_level_pressure',None,100,5,'surface'), 'T2M':('2m_temperature',None,1,3,'surface'), 'Z10':('geopotential',10,9.80665,300,'strato'), 'U10':('u_component_of_wind',10,1,10,'strato'), 'SST':('sea_surface_temperature',None,1,1,'boundary'), 'SNOW':('snow_depth',None,1,.03,'boundary'), 'PV':('potential_vorticity',300,1,1e-6,'circulation'), 'SP':('surface_pressure',None,100,6,'surface')}
CORE=['Z500','T850','U300','V300','Q850','U850','V850','U500','V500','T500','T700','MSLP','T2M','Z10','U10']
TREND={'Z500','T850','T2M','T500','T700','SST','Z10'}
DERIVED={'JET':(8,'jet'),'QFLUX_U':(.006,'moisture'),'QFLUX_V':(.006,'moisture'),'COLDADV':(3,'thermal'),'PV_PROXY':(1e-6,'circulation')}
GROUPS={'Atlantic':['AO','NAO','PNA','EA','EAWR','SCA','WP','EPNP','TNH','POL','PT'],'Pacific':['NINO34','SOI','PDO'],'MJO':['RMM1','RMM2'],'QBO':['QBO'+str(i) for i in [100,90,80,70,60,50,45,40,35,30,25,20,15,12,10]],'Indian':['IOD']}
GW=dict(zip(GROUPS,[.35,.25,.15,.15,.10]))
DEFAULT={'climate':.25,'wide':.15,'med':.20,'levant':.25,'polar':.10,'future':.05}
PRESETS=[{'climate':.35,'wide':.2,'med':.2,'levant':.15,'polar':.10}, {'climate':.20,'wide':.15,'med':.25,'levant':.30,'polar':.10},{'climate':.10,'wide':.15,'med':.25,'levant':.40,'polar':.10},{'climate':.50,'wide':.15,'med':.15,'levant':.15,'polar':.05},{'climate':0,'wide':.25,'med':.30,'levant':.35,'polar':.10}]
def dateshift(d,n):return (date.fromisoformat(d)+timedelta(days=n)).isoformat()
def yearof(d):return int(d[:4])
def seasonal_date(issue,y):
    d=date.fromisoformat(issue);return date(y,d.month,min(d.day,28) if d.month==2 else d.day).isoformat()
def grid_points(r):
    la,lo=REGIONS[r];return [(float(a),float(b)) for a in la for b in lo]
def diag(fields,r):
    a=dict(fields); la,lo=REGIONS[r];cos=np.cos(np.radians(la))[None,:,None];R=6371000.
    def grad(x):return (np.gradient(x,np.radians(lo),axis=2)/(R*cos),np.gradient(x,np.radians(la),axis=1)/R)
    if {'U300','V300'}<=a.keys():a['JET']=np.hypot(a['U300'],a['V300'])
    if {'Q850','U850','V850'}<=a.keys():a['QFLUX_U']=a['Q850']*a['U850'];a['QFLUX_V']=a['Q850']*a['V850']
    if {'T850','U850','V850'}<=a.keys():
        dx,dy=grad(a['T850']);a['COLDADV']=-(a['U850']*dx+a['V850']*dy)*86400 # K/day
    if {'U500','V500','T500','T700'}<=a.keys():
        # Hydrostatic vertical component only, not full Ertel PV, centered approx 600 hPa.
        dx,_=grad(a['V500']);_,dy=grad(a['U500']);f=2*7.292115e-5*np.sin(np.radians(la))[None,:,None]
        theta500=a['T500']*(1000/500)**.286;theta700=a['T700']*(1000/700)**.286
        a['PV_PROXY']=-9.80665*(f+dx-dy+a['U500']*np.tan(np.radians(la))[None,:,None]/R)*(theta700-theta500)/20000
    return a

def spatial_loss(ref,hist,years,refyear,r,key):
    """Fit climatology/scales on strictly earlier historical years. Equal day, area-weighted grid."""
    hist=np.asarray(hist,dtype='float64');ref=np.asarray(ref,dtype='float64'); years=np.asarray(years)
    # fit one trend per grid cell across seasonal window means; preserve daily evolution
    center=years.mean(); t=years-center
    if key in TREND and len(set(years))>=15 and np.var(years)>0:
        annual=np.nanmean(hist,axis=1); baseline=np.nanmean(annual,axis=0)
        valid=np.isfinite(annual); num=np.nansum((annual-baseline)*t[:,None,None],axis=0);den=np.sum(valid*t[:,None,None]**2,axis=0)
        slope=np.divide(num,den,out=np.zeros_like(num),where=den>0)
        hist=hist-t[:,None,None,None]*slope;ref=ref-(refyear-center)*slope
    clim=np.nanmean(hist,axis=0)
    floor=(SPECS[key][3] if key in SPECS else DERIVED[key][0])*.35
    scale=np.maximum(np.nanstd(hist,axis=0),floor)
    area=np.broadcast_to(np.cos(np.radians(REGIONS[r][0]))[None,:,None],ref.shape)
    ok=np.isfinite(ref)&np.isfinite(clim)&(np.isfinite(hist).mean(axis=0)>=.9)
    if ok.sum()<max(10,ref.size*(.12 if key in ('SST','SNOW') else .75)):return None
    x=(ref-clim)/scale;y=(hist-clim)/scale
    def wmean(z,m,w):
        ww=np.where(m,w,0);return np.divide(np.sum(np.where(m,z,0)*ww,axis=(-3,-2,-1)),ww.sum(axis=(-3,-2,-1)),out=np.full(z.shape[:-3],np.nan),where=ww.sum(axis=(-3,-2,-1))>0)
    mask=ok[None]&np.isfinite(y);coverage=(mask*area).sum(axis=(1,2,3))/(ok*area).sum()
    amp=wmean((y-x)**2,mask,area)
    # cosine similarity of anomaly patterns (not correlation of raw fields).
    cross=wmean(y*x,mask,area);xx=wmean(np.broadcast_to(x,y.shape)**2,mask,area);yy=wmean(y*y,mask,area)
    corr=np.divide(cross,np.sqrt(xx*yy),out=np.zeros_like(cross),where=xx*yy>1e-10);corr=np.where((xx<=1e-10)&(yy<=1e-10),1,corr);corr=np.clip(corr,-1,1)
    delta=y[:,1:]-y[:,:-1]-(x[1:]-x[:-1]);tm=mask[:,1:]&mask[:,:-1]
    tendency=wmean(delta**2,tm,area[1:])
    loss=.55*amp+.25*(2*(1-corr))+.20*tendency
    loss[coverage<.85]=np.nan
    return loss

def physical_scores(ref,pool):
    ids=list(pool);years=[yearof(i) for i in ids];out={i:{} for i in ids};used={}
    # Baseline fit uses one unshifted year per year if caller provides one anchor; shifted pools are scored together but year duplicates equal.
    for r,rf in ref.items():
        groups={}; fields=[]
        for k,x in rf.items():
            if k not in SPECS and k not in DERIVED:continue
            if not all(k in pool[i].get(r,{}) for i in ids):continue
            a=np.stack([pool[i][r][k] for i in ids]);loss=spatial_loss(x,a,years,yearof(ref.issue) if hasattr(ref,'issue') else max(years)+1,r,k)
            if loss is None or not np.isfinite(loss).any():continue
            g=SPECS[k][4] if k in SPECS else DERIVED[k][1];groups.setdefault(g,[]).append(loss);fields.append(k)
        if not groups:continue
        a=np.stack([np.mean(v,axis=0) for v in groups.values()]);score=np.mean(a,axis=0)
        used[r]=fields
        for i,v in zip(ids,score):out[i][r]=float(v) if np.isfinite(v) else None
    return out,used

class Fingerprint(dict):
    def __init__(self,issue,data):super().__init__(data);self.issue=issue

def select(rows,weights,k=10,threshold=0):
    """Strict common components; choose one anchor per year AFTER physical scoring."""
    active={n:w for n,w in weights.items() if w>0};s=sum(active.values());rank=[]
    if not s:return []
    for r in rows:
        if any(r.get('costs',{}).get(n) is None or not np.isfinite(r['costs'][n]) for n in active):continue
        d=np.sqrt(sum(r['costs'][n]*w for n,w in active.items())/s)
        if threshold and d>threshold:continue
        rank.append(dict(r,distance=float(d)))
    rank.sort(key=lambda r:r['distance']);seen=set();rank=[r for r in rank if not (r['year'] in seen or seen.add(r['year']))][:k]
    if len(rank)<3:return []
    # Fixed bandwidth, not candidate-set median; tune only on training cases.
    d=np.array([r['distance'] for r in rank]);w=np.exp(-.5*(d*d-d[0]*d[0]));w/=w.sum()
    for r,v in zip(rank,w):r['weight']=float(v)
    return rank

def climate_scores(series,issue,anchors):
    """Same release lag for candidate/reference; all 32 series grouped; no future observations."""
    def day(s):return date.fromisoformat(s).toordinal()
    def mon(s):return int(s[:4])*12+int(s[5:7])-1
    def idx(s,ds):return day(ds) if s['daily'] else mon(ds)
    def get(s,i):
        j=i-idx(s,s['start']);v=s['values'][j] if 0<=j<len(s['values']) else None;return np.nan if v is None else float(v)
    def feat(s,t):
        if s['daily']:
            a=np.array([get(s,i) for i in range(t-29,t+1)]);x=a[-7:];y=a[-14:-7]
            return np.array([np.nanmean(x) if np.isfinite(x).sum()>=5 else np.nan,np.nanmean(a) if np.isfinite(a).sum()>=21 else np.nan,np.nanmean(x)-np.nanmean(y) if min(np.isfinite(x).sum(),np.isfinite(y).sum())>=5 else np.nan])
        a=np.array([get(s,i) for i in range(t-2,t+1)]);return np.array([a[-1],a.mean(),a[-1]-a[0]])
    n=len(anchors);loss=np.zeros(n);mass=np.zeros(n);total=0.;used={}
    for g,keys in GROUPS.items():
        gl=np.zeros(n);gm=np.zeros(n);gt=0.
        for k in keys:
            if k not in series:continue
            s=series[k];cut=day(issue)-2 if s['daily'] else mon(dateshift(issue,-15))-1
            last=min(cut,idx(s,s['start'])+len(s['values'])-1);maxage=45 if s['daily'] else 5
            while last>=cut-maxage and not np.isfinite(get(s,last)):last-=1
            if last<cut-maxage:continue
            f=feat(s,last);a=np.stack([feat(s,idx(s,x)-(idx(s,issue)-last)) for x in anchors]);std=np.nanstd(a,axis=0);good=np.isfinite(f)&(std>1e-7)
            if not good.any():continue
            z=(a[:,good]-f[good])/std[good];ok=np.isfinite(z);fresh=max(.2,1-(cut-last)/(maxage+1))
            gl+=fresh*np.mean(np.where(ok,z*z,2.25),axis=1);gm+=fresh*ok.mean(axis=1);gt+=fresh;used[k]=last
        if gt:loss+=GW[g]*gl/gt;mass+=GW[g]*gm/gt;total+=GW[g]
    if not total:return dict.fromkeys(anchors,None),[]
    return {a:(float(l/total) if m/total>=.70 else None) for a,l,m in zip(anchors,loss,mass)},list(used)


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

def scores(ref,pool,series,issue,bases,detail=False):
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
    region_detail={}
    def physical(target):
        regloss=[];regweights=[];region_detail[target]={}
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
                a=np.stack(gl);regloss.append(np.where(np.isfinite(a).mean(axis=0)>=.75,np.nanmean(a,axis=0),np.nan));regweights.append(rw);region_detail[target][r]=regloss[-1]
        if len(regloss)!=len(REGW[target]):return np.full(n,np.nan)
        return np.average(np.stack(regloss),axis=0,weights=regweights)
    pl={t:physical(t) for t in TARGETS}
    polar=[v for k in ('Z10','U10') if (v:=finite_loss(ref,pool,ids,'polar',k,yearof(issue))) is not None]
    if polar:
        z=np.nanmean(np.stack(polar),axis=0)
        for t,w in [('rain',.05),('circulation',.10)]:
            pl[t]=np.where(np.isfinite(z),(1-w)*pl[t]+w*z,pl[t])
    individual={}
    if detail:
        for k,s in series.items():
            if any(k in group for group in GROUPS.values()):
                v,used=climate_scores({k:s},issue,ids)
                if used:individual[k]=v
        if mjo:individual['MJO']=mjo
    for j,i in enumerate(ids):
        if detail:out[i]['components']={}
        for t in TARGETS:
            raw={'simple':simple[i],'climate':climate[i],'physical':pl[t][j],'regime':reg[j]};out[i]['costs'][t]={k:float(v) if v is not None and np.isfinite(v) else None for k,v in raw.items()}
            if detail:
                raw2={k:v.get(i) for k,v in individual.items()}
                raw2.update({r:v[j] for r,v in region_detail[t].items()})
                raw2.update({'polar':z[j] if polar else None,'regime':reg[j]})
                for key in sorted(allkeys):
                    vv=[(fields[r][key][j],rw) for r,rw in REGW[t].items() if key in fields[r] and np.isfinite(fields[r][key][j])]
                    raw2['field_'+key]=sum(x*w for x,w in vv)/sum(w for x,w in vv) if sum(w for _,w in vv)>=.60 else None

                out[i]['components'][t]={k:float(v) if v is not None and np.isfinite(v) else None for k,v in raw2.items()}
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
            best=min(candidates,key=lambda k:(metrics(tr,k)['mse'],k[1],list(candidates).index(k))); trainbase=metrics(tr,('climatology',0.))['mse']; train_skill=1-metrics(tr,best)['mse']/max(trainbase,1e-12)
            if train_skill<.05:best=('climatology',0.)
            base=metrics(te,('climatology',0.)); sel=metrics(te,best)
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
            if v.get('status')!='ok' or not analog:alpha=0.
            members=mixed(analog,base,alpha);d=distribution(members,weather,t,a,b); bd=distribution(base,weather,t,a,b)
            result[t][wid]={'a':a,'b':b,'preset':preset,'alpha':alpha,'members':members,'analogs':analog,'baseline_members':base,'summary':summary(d),'baseline':summary(bd),'reason':'Selected on training; holdout is diagnostic only' if alpha else 'Climatology fallback: skill/coverage not established'}
    result['circulation']={wid:{'analogs':choose(rows,'circulation','regime'),'a':a,'b':b,'reason':'Experimental circulation analogs; no independent Z500 forecast skill yet'} for wid,a,b in windows(horizon)}
    return result

# V5 manual controls. Similarity is a heuristic, not event probability.
MANUAL_KEYS=['wide','med','levant','polar','regime','MJO']+[k for g in GROUPS.values() for k in g]+['field_'+k for k in sorted(set(k for m in FIELD_GROUPS.values() for g in m.values() for k in g))]
DEFAULT_MANUAL={'wide':10,'med':15,'levant':20,'polar':5,'regime':10,'AO':10,'NAO':10,'NINO34':10,'QBO30':5,'MJO':5}
def normalize_config(config):
    if not isinstance(config,dict):raise ValueError('Settings must be a JSON object')
    out={}
    for target,c in config.items():
        if target not in TARGETS or not isinstance(c,dict):raise ValueError('Unknown target/settings')
        def bounded(key,default,lo,hi):
            x=float(c.get(key,default))
            if not np.isfinite(x) or not lo<=x<=hi:raise ValueError('Invalid '+key)
            return x
        w=c.get('weights',DEFAULT_MANUAL)
        if not isinstance(w,dict) or any(k not in MANUAL_KEYS or not np.isfinite(float(v)) or not 0<=float(v)<=100 for k,v in w.items()):raise ValueError('Invalid weights')
        w={k:float(v) for k,v in w.items() if float(v)>0}
        if not w:raise ValueError('Select at least one component')
        ex=sorted(set(int(y) for y in c.get('exclude',[])))
        if any(not 1900<=y<=2100 for y in ex):raise ValueError('Invalid excluded season')
        out[target]={'weights':w,'k':int(bounded('k',10,3,60)),'threshold':bounded('threshold',0,0,100),'bandwidth':bounded('bandwidth',1,.25,4),'alpha':1. if target=='circulation' else bounded('alpha',1,0,1),'exclude':ex}
    return out

def manual_rank(rows,target,c):
    w=c['weights'];total=sum(w.values());ranked=[]
    # Globally unavailable components never silently disappear. Partial data get a penalty.
    for r in rows:
        if r['year'] in c['exclude']:continue
        costs=r.get('components',{}).get(target,{})
        ok={k:v for k in w if (v:=costs.get(k)) is not None and np.isfinite(v)}
        coverage=sum(w[k] for k in ok)/total
        if coverage<.75:continue
        d2=sum(w[k]*max(0,ok.get(k,2.25)) for k in w)/total+.10*(r['shift']/7)**2
        sim=100*np.exp(-.5*d2)
        if sim<c['threshold']:continue
        ranked.append({'anchor':r['anchor'],'year':r['year'],'shift':r['shift'],'distance':float(np.sqrt(d2)),'similarity':float(sim),'coverage':coverage})
    ranked.sort(key=lambda r:(r['distance'],r['anchor']));seen=set();ranked=[r for r in ranked if not (r['year'] in seen or seen.add(r['year']))][:c['k']]
    if len(ranked)<3:return []
    d=np.array([r['distance']**2 for r in ranked]);ww=np.exp(-.5*(d-d.min())/c['bandwidth']**2);ww/=ww.sum()
    for r,v in zip(ranked,ww):r['weight']=float(v)
    return ranked

def manual_forecast(rows,weather,horizon,config,automatic):
    import copy
    result=copy.deepcopy(automatic)
    for target,c in config.items():
        for wid,a,b in windows(horizon):
            eligible=rows if target=='circulation' else [r for r in rows if member_value(weather,r['anchor'],target,a,b) is not None]
            chosen=manual_rank(eligible,target,c)
            if not chosen:raise ValueError(f'{target}/{wid}: fewer than 3 manual analogs meet settings')
            if target=='circulation':result[target][wid]={'a':a,'b':b,'analogs':chosen,'reason':'Manual unverified circulation analogs'};continue
            base=climatology(eligible,weather,target,a,b);alpha=c['alpha'];members=mixed(chosen,base,alpha);d=distribution(members,weather,target,a,b);bd=distribution(base,weather,target,a,b)
            if d is None or bd is None:raise ValueError('Incomplete weather coverage')
            result[target][wid]={'a':a,'b':b,'preset':'manual','alpha':alpha,'analogs':chosen,'members':members,'baseline_members':base,'summary':summary(d),'baseline':summary(bd),'reason':'User-selected settings; not automatic calibration'}
    return result

def manual_verification(cases,weather,horizon,config):
    out={}
    for target,c in config.items():
        if target=='circulation':continue
        out[target]={}
        for wid,a,b in windows(horizon):
            groups={}
            for case in cases:
                if case['year']<2015:continue
                actual=member_value(weather,case['issue'],target,a,b)
                if actual is None:continue
                eligible=[r for r in case['rows'] if member_value(weather,r['anchor'],target,a,b) is not None];chosen=manual_rank(eligible,target,c);base=climatology(eligible,weather,target,a,b)
                if not chosen or not base:continue
                bd=distribution(base,weather,target,a,b);d=distribution(mixed(chosen,base,c['alpha']),weather,target,a,b)
                if d is None or bd is None:continue
                groups.setdefault(case['year'],[]).append([(d[1]@d[0]-actual)**2,(bd[1]@bd[0]-actual)**2])
            v=np.mean([np.mean(x,axis=0) for x in groups.values()],axis=0) if groups else None
            out[target][wid]={'seasons':len(groups),'cases':sum(map(len,groups.values())),'skill':float(1-v[0]/v[1]) if v is not None and len(groups)>=5 and v[1]>1e-12 else None,'rmse':float(np.sqrt(v[0])) if v is not None else None}
    return out
