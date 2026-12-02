"""V3 numerical core. No network, no simulated observations in operational path."""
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

def weather_summary(w):
    if not w:return None
    try:
        rain=np.asarray(w['rain'],float);temp=np.asarray(w['temp'],float)
        if not np.isfinite(rain).all() or not np.isfinite(temp).all():return None
        area=np.repeat(np.cos(np.radians(np.arange(30,37.51,1.5))),6)
        if rain.ndim!=2 or rain.shape[1]!=len(area):area=np.ones(rain.shape[1])
        return [float(np.average(rain.sum(axis=0),weights=area)),float(np.average(temp.mean(axis=0),weights=area))]
    except (KeyError,ValueError,TypeError):return None

def verify(cases,weather,k=10):
    """Training 2000–2014, test >=2015. Historical-only hybrid; no live forecast leakage."""
    def predict(case,weights):
        good=[r for r in case['rows'] if weather_summary(weather.get(r['anchor'])) is not None];rr=select(good,weights,k)
        if not rr:return None
        return np.sum([np.array(weather_summary(weather[r['anchor']]))*r['weight'] for r in rr],axis=0)
    entries=[]
    for c in cases:
        actual=weather_summary(weather.get(c['issue'])); prior=[weather_summary(weather.get(r['anchor'])) for r in c['rows'] if r.get('shift',0)==0];prior=[v for v in prior if v is not None]
        if actual is None or len(prior)<10:continue
        b=np.mean(prior,axis=0);scale=np.maximum(np.std(prior,axis=0),[5,.5]);pure=predict(c,{'climate':1});phy=predict(c,PRESETS[-1]);pred=[predict(c,w) for w in PRESETS]
        if pure is None or phy is None or any(v is None for v in pred):continue
        entries.append((c['issue'],np.array(actual),b,scale,pure,phy,pred))
    train=[x for x in entries if 2000<=yearof(x[0])<=2014];test=[x for x in entries if yearof(x[0])>=2015]
    if len(train)<8 or len(test)<5:return {'status':'insufficient','train':len(train),'test':len(test)}
    errs=[np.mean([np.mean(((x[6][j]-x[1])/x[3])**2) for x in train]) for j in range(len(PRESETS))];j=int(np.argmin(errs));out={}
    for name,ix in [('climatology',2),('indices',4),('physics',5),('calibrated',6)]:
        p=np.stack([x[ix][j] if ix==6 else x[ix] for x in test]);a=np.stack([x[1] for x in test]);out[name]={'rmse':np.sqrt(np.mean((p-a)**2,axis=0)).tolist(),'mae':np.mean(abs(p-a),axis=0).tolist()}
    prob=[];actuals=[];climprob=[];crps=[];climcrps=[]
    def score_crps(vals,weights,actual):
        vals=np.asarray(vals);weights=np.asarray(weights);return float(np.sum(weights*abs(vals-actual))-.5*np.sum(weights[:,None]*weights[None,:]*abs(vals[:,None]-vals[None,:])))
    test_dates={x[0] for x in test}
    for c in cases:
        if c['issue'] not in test_dates:continue
        ac=weather_summary(weather.get(c['issue']));good=[r for r in c['rows'] if weather_summary(weather.get(r['anchor'])) is not None]
        prior=np.asarray([weather_summary(weather[r['anchor']]) for r in good if r.get('shift',0)==0]);rr=select(good,PRESETS[j],k)
        if not rr or len(prior)<10:continue
        vals=np.asarray([weather_summary(weather[r['anchor']]) for r in rr]);ww=np.asarray([r['weight'] for r in rr]);th=np.median(prior[:,0]);prob.append(float(ww@(vals[:,0]>th)));actuals.append(float(ac[0]>th));climprob.append(float(np.mean(prior[:,0]>th)));crps.append([score_crps(vals[:,q],ww,ac[q]) for q in (0,1)]);climcrps.append([score_crps(prior[:,q],np.ones(len(prior))/len(prior),ac[q]) for q in (0,1)])
    if prob:
        b=float(np.mean((np.array(prob)-actuals)**2));b0=float(np.mean((np.array(climprob)-actuals)**2));out['probabilistic']={'brier':b,'brier_reference':b0,'brier_skill':1-b/max(b0,1e-9),'crps':np.mean(crps,axis=0).tolist(),'crps_reference':np.mean(climcrps,axis=0).tolist(),'reliability':[{'n':sum(lo<=p<(lo+.25) or lo==.75 and p==1 for p in prob),'forecast_mean':float(np.mean([p for p in prob if lo<=p<lo+.25 or lo==.75 and p==1])),'observed_frequency':float(np.mean([a for p,a in zip(prob,actuals) if lo<=p<lo+.25 or lo==.75 and p==1]))} for lo in (0,.25,.5,.75) if any(lo<=p<lo+.25 or lo==.75 and p==1 for p in prob)]}
    out['skill']=(1-(np.array(out['calibrated']['rmse'])/np.maximum(out['climatology']['rmse'],1e-8))**2).tolist()
    return {'status':'ok','train':len(train),'test':len(test),'weights':PRESETS[j],'metrics':out,'test_years':[yearof(x[0]) for x in test], 'note':'Historical physical+index only; EC46/IFS reforecasts not included'}
