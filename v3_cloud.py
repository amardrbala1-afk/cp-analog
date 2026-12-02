"""Operational cloud producer; GitHub runner only. Output contains real data or explicit errors."""
import argparse, json, os, re, time, hashlib, io, tempfile
import resource, faulthandler
faulthandler.enable()
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
from urllib.parse import urljoin
import numpy as np
import pandas as pd
import xarray as xr
import requests
from v3_engine import *
WB='gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr'
AR='gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
ARCH='https://archive-api.open-meteo.com/v1/archive';SEASON='https://seasonal-api.open-meteo.com/v1/seasonal';IFS='https://api.open-meteo.com/v1/ecmwf'
CACHE=Path('.v3_cache');CACHE.mkdir(exist_ok=True)
POINTS=[(float(a),float(b)) for a in [30,31.5,33,34.5,36,37.5] for b in [33,34.5,36,37.5,39,40.5]]
# compact medium-range comparison points, not full upper forecast grids
FP=[(60,-30),(45,-30),(60,10),(45,10),(55,40),(40,30),(35,35),(30,35),(45,50)]
WPTS=POINTS+FP
SESSION=requests.Session(); SESSION.headers['User-Agent']='CP-ANALOG-research/3.0'
def log(*a):print(*a,flush=True)
def resources():
    try:
        avail=next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
        return f'RSS peak={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MiB; available={int(avail)/1024:.0f} MiB'
    except Exception:
        return 'memory stats unavailable' 
def http(url,params=None):
    for i in range(3):
        try:
            r=SESSION.get(url,params=params,timeout=(15,100));r.raise_for_status();return r
        except requests.RequestException as e:
            if getattr(e.response,'status_code',None) not in (429,500,502,503,504,None):raise RuntimeError(str(e)+' '+e.response.text[:240]) from e
            if i==2:raise
            retry=getattr(e.response,'headers',{}).get('Retry-After','');time.sleep(min(120,int(retry)) if retry.isdigit() else (25*(i+1) if getattr(e.response,'status_code',None)==429 else 3*(i+1)))
def dump(x,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')));tmp.replace(path)
def cached(key,fn):
    p=CACHE/(hashlib.sha256(key.encode()).hexdigest()+'.json');
    if p.exists():return json.loads(p.read_text())
    x=fn();dump(x,p);return x

def arrjson(x):
    x=np.asarray(x,dtype=float);return np.where(np.isfinite(x),np.round(x,5),None).tolist()
def archive_indices(refresh=False):
    """Update like-for-like sources. Reject incompatible history or stale data; retain bundled data."""
    s=Path('index.html').read_text();data=json.loads(re.search(r'<script[^>]*id="data"[^>]*>(.*?)</script>',s,re.S)[1]);status={}
    if Path('data/v3_indices.json').exists():
        try:
            old=json.loads(Path('data/v3_indices.json').read_text())['series']
            for k,v in old.items():
                if k in data and v['start']==data[k]['start'] and v['daily']==data[k]['daily'] and len(v['values'])>=len(data[k]['values']):data[k]=v
        except Exception as e:log('Prior index report not usable',str(e)[:160])
    if not refresh:
        log('Index network refresh skipped for diagnostic run; using retained/bundled archive')
        for k,v in data.items():
            last=max(i for i,x in enumerate(v['values']) if x is not None)
            end=pd.date_range(v['start'],periods=last+1,freq='D' if v['daily'] else 'MS')[-1]
            status[k]={'state':'retained','last':str(end.date()),'note':'Live refresh disabled for this run'}
        return data,status
    def apply(k,rows,source):
        old=data[k];d={str(t)[:10]:float(v) for t,v in rows if np.isfinite(v) and abs(v)<90};old_dates=pd.date_range(old['start'],periods=len(old['values']),freq='D' if old['daily'] else 'MS');oldvalid={str(t.date()):v for t,v in zip(old_dates,old['values']) if v is not None};oldend=max(oldvalid)
        overlap=sorted(set(d)&set(oldvalid)); recent=overlap[-min(len(overlap),240):]
        if len(recent)<12 or np.median([abs(d[t]-oldvalid[t]) for t in recent])>(.5 if k.startswith('QBO') else .08):raise ValueError('Source definition/history mismatch')
        if max(d)<oldend:raise ValueError('Source older than bundled archive')
        # retain existing versions and append new records; revisions not silently merged
        merged={**oldvalid,**{t:v for t,v in d.items() if t>oldend}}
        ts=pd.date_range(old['start'],max(merged),freq='D' if old['daily'] else 'MS');data[k]={**old,'values':[merged.get(str(t.date())) for t in ts]};status[k]={'state':'checked','last':max(merged),'source':source}
    def group(keys,fn):
        log("Index source:", ",".join(keys))
        try:fn()
        except Exception as e:
            log('Index source failed:', ','.join(keys),str(e)[:250])
            for k in keys:
                if k not in status:status[k]={'state':'bundled','error':str(e)[:250]}
    for k,l in [('AO','z1000'),('NAO','z500'),('PNA','z500')]:
        def cpc(k=k,l=l):
            url=f'https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.{k.lower()}.cdas.{l}.19500101_current.csv';d=pd.read_csv(io.StringIO(http(url).text));apply(k,zip(pd.to_datetime(d[['year','month','day']]),d.iloc[:,3]),url)
        group([k],cpc)
    def mjo():
        u='https://www.bom.gov.au/clim_data/IDCKGEM000/rmm.74toRealtime.txt';rows=[]
        for l in http(u).text.splitlines():
            a=l.split()
            if len(a)>=7 and a[0].isdigit():rows.append((date(*map(int,a[:3])).isoformat(),float(a[3]),float(a[4])))
        for j,k in enumerate(['RMM1','RMM2'],1):apply(k,[(r[0],r[j]) for r in rows],u)
    group(['RMM1','RMM2'],mjo)
    def tele():
        u='https://ftp.cpc.ncep.noaa.gov/wd52dg/data/indices/tele_index.nh';rows=[]
        for l in http(u).text.splitlines():
            if re.match(r'^\s*\d{4}\s+\d{1,2}\s',l):
                a=re.findall(r'[+-]?\d+(?:\.\d+)?',l)
                if len(a)==13:rows.append((date(int(a[0]),int(a[1]),1).isoformat(),list(map(float,a[2:]))))
        for k,j in {'EA':1,'WP':2,'EPNP':3,'EAWR':5,'SCA':6,'TNH':7,'POL':8,'PT':9}.items():
            try:apply(k,[(t,v[j]) for t,v in rows],u)
            except Exception as e:status[k]={'state':'bundled','error':str(e)}
    group(['EA','WP','EPNP','EAWR','SCA','TNH','POL','PT'],tele)
    def monthrows(k,u):
        rows={}
        for l in http(u).text.splitlines():
            if re.match(r'^\s*\d{4}(?=\s|[-+])',l):
                a=re.findall(r'[+-]?\d+(?:\.\d+)?',l)
                if len(a)==13 and 1800<=int(a[0])<=2100:
                    for m,v in enumerate(a[1:],1):rows.setdefault(date(int(a[0]),m,1).isoformat(),float(v))
        apply(k,rows.items(),u)
    for k,u in [('NINO34','https://psl.noaa.gov/data/timeseries/month/data/nino34.long.anom.data'),('PDO','https://psl.noaa.gov/data/timeseries/month/data/pdo.timeseries.sstens.data.txt'),('SOI','https://www.cpc.ncep.noaa.gov/data/indices/soi')]:group([k],lambda k=k,u=u:monthrows(k,u))
    def iod():
        u='https://www.cpc.ncep.noaa.gov/products/international/ocean_monitoring/IODMI/mnth.ersstv6.clim19912020.dmi_current.txt';rows=[]
        for l in http(u).text.splitlines():
            a=l.split()
            if len(a)==5 and a[0].isdigit() and a[1].isdigit() and 1<=int(a[1])<=12:rows.append((date(int(a[0]),int(a[1]),1).isoformat(),float(a[-1])))
        apply('IOD',rows,u)
    group(['IOD'],iod)
    def qbo():
        import h5py
        u='https://www.atmohub.kit.edu/english/807.php';page=http(u).text
        links=re.findall(r'href=[\"\']([^\"\']+radiosonde_tropical_eastward_wind_\d+-\d+\.nc[^\"\']*)[\"\']',page,re.I)
        if not links:raise ValueError('KIT netCDF link not found')
        link=urljoin(u,links[-1]);b=http(link).content
        with h5py.File(io.BytesIO(b),'r') as f:
            t=pd.to_datetime(f['time'][:],unit='D',origin='1950-01-01');p=f['pressure'][:];v=f['u'][:]
            for j,lev in enumerate(p):
                k='QBO'+str(int(lev))
                if k not in data:continue
                try:apply(k,zip(t,v[:,j]),link)
                except Exception as e:status[k]={'state':'bundled','error':str(e)}
    group(GROUPS['QBO'],qbo)
    for k in data:
        st=status.setdefault(k,{'state':'bundled'});s=data[k];last=max(i for i,v in enumerate(s['values']) if v is not None);st['last']=str(pd.date_range(s['start'],periods=last+1,freq='D' if s['daily'] else 'MS')[-1].date())
    return data,status

class Reader:
    def __init__(self):
        log('Opening WeatherBench2',resources());self.wb=self.open(WB)
        log('WeatherBench2 opened',resources())
        log('Opening ARCO ERA5',resources());self.ar=self.open(AR)
        log('ARCO ERA5 opened',resources())
    @staticmethod
    def open(url):
        ds=xr.open_zarr(url,storage_options={'token':'anon'},chunks=None);start=ds.attrs.get('valid_time_start');stop=ds.attrs.get('valid_time_stop_era5t',ds.attrs.get('valid_time_stop'))
        if start and stop:ds=ds.sel(time=slice(start,stop))
        return ds
    def source(self,times,key):
        var,lev,*_=SPECS[key]
        for ds in [self.wb,self.ar]:
            if var in ds and (lev is None or lev in ds.level.values) and np.datetime64(times[0])>=ds.time.values[0] and np.datetime64(times[-1])<=ds.time.values[-1]:return ds
        raise KeyError(key+' not in archive or time range')
    def extract(self,key,times,pts):
        var,lev,div,*_=SPECS[key];ds=self.source(times,key)
        lat=np.asarray([x[0] for x in pts]);lon=np.asarray([x[1] for x in pts])
        if np.min(ds.longitude.values)>=0:lon=lon%360
        lat_idx=ds.indexes['latitude'].get_indexer(lat,method='nearest')
        lon_idx=ds.indexes['longitude'].get_indexer(lon,method='nearest')
        ti=ds.indexes['time'].get_indexer(times)
        if np.any(ti<0):raise KeyError('Missing exact timestamps for '+key)
        la,li=np.unique(lat_idx,return_inverse=True);lo,lj=np.unique(lon_idx,return_inverse=True)
        a=ds[var]
        if lev is not None:a=a.sel(level=lev)
        # One time slice at a time; orthogonal selection and gather the original paired points.
        rows=[]
        for j in ti:
            slab=a.isel(time=int(j),latitude=la,longitude=lo).transpose('latitude','longitude').load().values
            rows.append(slab[li,lj]/div)
        return np.stack(rows)
    def fingerprint(self,anchor,lag):
        times=pd.date_range(pd.Timestamp(anchor)-pd.Timedelta(days=12+lag)+pd.Timedelta(hours=12),periods=7,freq='D');raw={r:{} for r in REGIONS};omitted=[]
        for k in CORE+['SP','SST','SNOW','PV']:
            regs=['polar'] if k in ['Z10','U10'] else ['wide','med','levant'];pts=list(dict.fromkeys(p for r in regs for p in grid_points(r)));idx={p:i for i,p in enumerate(pts)}
            try:
                log("Field",anchor,k,"points",len(pts),resources())
                a=self.extract(k,times,pts)
                if np.isfinite(a).mean()<(.12 if k=='SST' else .90):raise ValueError('incomplete '+k+' '+anchor)
                for r in regs:
                    la,lo=REGIONS[r];raw[r][k]=a[:,[idx[p] for p in grid_points(r)]].reshape(7,len(la),len(lo))
            except Exception as e:
                if k in CORE:raise
                omitted.append(k+': '+str(e)[:100])
        for r,v in raw.items():
            if 'SP' in v:
                for k in list(v):
                    lev=SPECS[k][1]
                    if lev is not None:v[k]=np.where(v['SP']>=lev,v[k],np.nan)
        return Fingerprint(anchor,{r:diag(v,r) for r,v in raw.items()}),omitted
    def future_upper(self,anchor,leads):
        times=pd.DatetimeIndex([pd.Timestamp(anchor)+pd.Timedelta(days=x,hours=12) for x in leads]);return {k:arrjson(self.extract(k,times,FP)) for k in ['Z500','T850']}

def params(points):return {'latitude':','.join(str(x[0]) for x in points),'longitude':','.join(str(x[1]) for x in points),'timezone':'GMT','cell_selection':'nearest'}
def history(anchor,gap,horizon):
    start=dateshift(anchor,gap);end=dateshift(start,horizon-1)
    def run():
        # use chunks to keep URL and per-request work bounded; same grid heights for all dates
        rows=[]
        for i in range(0,len(WPTS),15):
            p=WPTS[i:i+15];j=http(ARCH,{**params(p),'elevation':','.join(['nan']*len(p)),'models':'era5','start_date':start,'end_date':end,'daily':'temperature_2m_mean,precipitation_sum,pressure_msl_mean'}).json();j=j if isinstance(j,list) else [j]
            if len(j)!=len(p):raise ValueError('Unexpected archive point count')
            rows.extend(j)
        expected=pd.date_range(start,end).strftime('%Y-%m-%d').tolist()
        if any(x['daily']['time']!=expected for x in rows):raise ValueError('Archive dates mismatch')
        def v(k):return np.array([x['daily'][k] for x in rows],float).T
        rain=v('precipitation_sum');temp=v('temperature_2m_mean');mslp=v('pressure_msl_mean')
        if not all(np.isfinite(x).all() for x in (rain,temp,mslp)):raise ValueError('Incomplete archive weather response')
        return {'rain':arrjson(rain[:,:len(POINTS)]),'temp':arrjson(temp[:,:len(POINTS)]),'mslp':arrjson(mslp)}
    return cached('wx3|'+anchor+'|'+str(gap)+'|'+str(horizon),run)

def live_future(issue,gap,horizon):
    out={};errors={};start=dateshift(issue,gap);end=dateshift(start,horizon-1)
    try:
        j=http(SEASON,{**params(FP),'weekly':'pressure_msl_mean,temperature_2m_mean,precipitation_mean','models':'ecmwf_ec46_ensemble_mean'}).json();j=j if isinstance(j,list) else [j]
        if len(j)!=len(FP):raise ValueError('EC46 grid mismatch')
        times=j[0]['weekly']['time'];ix=[i for i,t in enumerate(times) if t>=start and dateshift(t,6)<=end and all(x['weekly']['pressure_msl_mean'][i] is not None for x in j)]
        if not ix:raise ValueError('No complete EC46 week inside target')
        out['ec46']={'offsets':[(date.fromisoformat(times[i])-date.fromisoformat(start)).days for i in ix],'mslp':[[x['weekly']['pressure_msl_mean'][i] for x in j] for i in ix],'dates':[times[i] for i in ix]}
    except Exception as e:errors['EC46']=str(e)[:250]
    try:
        leads=[x for x in (3,7,11) if gap<=x<gap+horizon];j=http(IFS,{**params(FP),'hourly':'geopotential_height_500hPa,temperature_850hPa','forecast_days':14}).json();j=j if isinstance(j,list) else [j]
        if len(j)!=len(FP) or not leads:raise ValueError('IFS grid/leads unavailable')
        z=[];t=[]
        for d in leads:
            key=dateshift(issue,d)+'T12:00';z.append([x['hourly']['geopotential_height_500hPa'][x['hourly']['time'].index(key)] for x in j]);t.append([x['hourly']['temperature_850hPa'][x['hourly']['time'].index(key)]+273.15 for x in j])
        if not np.isfinite(np.asarray(z,float)).all() or not np.isfinite(np.asarray(t,float)).all():raise ValueError('Incomplete upper forecast')
        out['ifs']={'leads':leads,'Z500':z,'T850':t}
    except Exception as e:errors['IFS']=str(e)[:250]
    return out,errors

def future_cost(f,w,upper):
    parts=[]
    if 'ec46' in f and w:
        a=np.asarray(w['mslp'],float);x=np.array([a[i:i+7,-len(FP):].mean(axis=0) for i in f['ec46']['offsets']]);y=np.asarray(f['ec46']['mslp'],float)
        if not np.isfinite(x).all():return None
        parts.append(float(np.mean(((x-y)/6)**2)))
    if 'ifs' in f and upper:
        for k,scale in [('Z500',110),('T850',4)]:
            x=np.asarray(upper[k],float);y=np.asarray(f['ifs'][k],float)
            if not np.isfinite(x).all():return None
            parts.append(float(np.mean(((x-y)/scale)**2)))
    return float(np.mean(parts)) if parts else None

def main():
    p=argparse.ArgumentParser();p.add_argument('--issue',default='');p.add_argument('--gap',type=int,default=1);p.add_argument('--horizon',type=int,default=30);p.add_argument('--first',type=int,default=1979);p.add_argument('--shift',type=int,choices=[0,7],default=0);p.add_argument('--out',default='data/v3_latest.json');p.add_argument('--refresh-indices',action='store_true');a=p.parse_args();issue=a.issue or datetime.now(timezone.utc).date().isoformat();date.fromisoformat(issue);now=datetime.now(timezone.utc).date().isoformat()
    if issue>now or not 1<=a.gap<=30 or not 7<=a.horizon<=90 or not 1979<=a.first<=2000:raise ValueError('Invalid job parameters')
    log('V3',issue,'forecast',dateshift(issue,a.gap),'horizon',a.horizon)
    log('Stage: indices',resources());series,updates=archive_indices(a.refresh_indices or os.getenv('CP_V3_REFRESH_INDICES')=='1');dump({'series':series,'status':updates},'data/v3_indices.json')
    log('Stage: indices complete',resources())
    reader=Reader();errors={};ref=None
    for lag in (0,3,7,14,21,28):
        try:log('Reference extra lag',lag);ref,omitted=reader.fingerprint(issue,lag);break
        except (ValueError,KeyError,IndexError) as e:log(str(e))
    if ref is None:raise RuntimeError('No complete reference. Previous publication retained.')
    pool={};weather={};bases={};yearlist=range(a.first,yearof(issue));shifts=range(-a.shift,a.shift+1,7) if a.shift else [0]
    for y in yearlist:
        base=seasonal_date(issue,y)
        for sh in shifts:
            t=dateshift(base,sh)
            if dateshift(t,a.gap+a.horizon-1)>=dateshift(issue,-15):continue
            log('Historical',t,'shift',sh)
            try:
                def produce():
                    q,_=reader.fingerprint(t,lag);return {r:{k:arrjson(v) for k,v in x.items()} for r,x in q.items()}
                raw=cached('fp3a|'+t+'|'+str(lag),produce);pool[t]=Fingerprint(t,{r:{k:np.asarray(v,float) for k,v in x.items()} for r,x in raw.items()});bases[t]=(y,sh)
            except Exception as e:errors[t]={'physical':str(e)[:220]};continue
            try:
                log("Weather archive",t,resources());weather[t]=history(t,a.gap,a.horizon)
            except Exception as e:errors.setdefault(t,{})['weather']=str(e)[:220]
    if len(set(y for y,_ in bases.values()))<15:raise RuntimeError('Fewer than 15 historical seasons. Previous publication retained.')
    log("Stage: live forecast",resources())
    fs,ferrors=live_future(issue,a.gap,a.horizon) if issue==now else ({},{'live':'Historical issue: live forecasts prohibited'})
    def make_rows(refdate,fp,sub,live=False):
        c,used=climate_scores(series,refdate,list(sub));phys,fields=physical_scores(fp,sub);rr=[]
        for t in sub:
            y,sh=bases[t];costs={'climate':c[t],**phys[t]}
            if live and fs:
                upper=None
                if 'ifs' in fs:
                    try:upper=cached('ifs-ver3|'+t+'|'+str(fs['ifs']['leads']),lambda:reader.future_upper(t,fs['ifs']['leads']))
                    except Exception as e:errors.setdefault(t,{})['ifs']=str(e)[:150]
                # require all active future components for comparability
                costs['future']=future_cost(fs,weather.get(t),upper) if ('ifs' not in fs or upper is not None) and ('ec46' not in fs or t in weather) else None
            rr.append({'anchor':t,'year':y,'shift':sh,'costs':costs})
        return rr,fields,used
    log("Stage: physical scoring",resources())
    rows,fields,used=make_rows(issue,ref,pool,True)
    cases=[]
    for t,(y,sh) in bases.items():
        if sh or y<2000 or t not in weather:continue
        # strictly older candidates; fixed current lag mimics publication lag but not vintage archives
        sub={d:v for d,v in pool.items() if bases[d][0]<y and dateshift(d,a.gap+a.horizon-1)<t}
        if len(sub)<10:continue
        log('Hindcast',t);rr,_,_=make_rows(t,pool[t],sub);cases.append({'issue':t,'rows':rr})
    log("Stage: verification",resources())
    bt=verify(cases,weather)
    weights=dict(DEFAULT);active=[k for k in weights if any(r['costs'].get(k) is not None for r in rows)];weights={k:v for k,v in weights.items() if k in active};s=sum(weights.values());weights={k:v/s for k,v in weights.items()}
    chosen=select(rows,weights)
    if len(chosen)<3:raise RuntimeError('Insufficient common coverage; previous publication retained')
    # LEVI experimental predictor: logistic relationship of physical diagnostics to above-median seasonal rain.
    levi=levi_fit(pool,ref,weather,bases)
    report={'schema':'cp-analog-v3','issue':issue,'start':dateshift(issue,a.gap),'gap':a.gap,'horizon':a.horizon,'generated_at':datetime.now(timezone.utc).isoformat(),'lag':lag,'reference_start':dateshift(issue,-12-lag),'reference_end':dateshift(issue,-6-lag),'fields':fields,'omitted_reference':omitted,'sources':[WB,AR,ARCH],'future_sources':list(fs),'future_errors':ferrors,'index_used':used,'index_status':updates,'rows':rows,'weather':weather,'points':POINTS,'weights':weights,'verification':bt,'levi':levi,'errors':errors,'regions':{r:{'lat':la.tolist(),'lon':lo.tolist()} for r,(la,lo) in REGIONS.items()},'shift':a.shift}
    dump(report,a.out);log('Report written',a.out,'rows',len(rows),'weather',len(weather),'lag',lag)

def levi_fit(pool,ref,weather,bases):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    def features(x):
        d=x['levant'];m=x['med'];w=x['wide'];return [np.nanmean(d['Z500']),np.nanmean(d['MSLP']),np.nanmean(d['Q850']),np.nanmean(d['COLDADV']),np.nanmean(m['QFLUX_U']),np.nanmean(w['JET'])]
    rows=[(bases[t][0],features(x),weather_summary(weather.get(t))) for t,x in pool.items() if bases[t][1]==0 and weather_summary(weather.get(t)) is not None]
    tr=[x for x in rows if x[0]<=2014];te=[x for x in rows if x[0]>=2015]
    if len(tr)<15 or len(te)<5:return {'status':'insufficient'}
    try:
        threshold=float(np.median([x[2][0] for x in tr]));X=np.asarray([x[1] for x in tr]);y=np.array([x[2][0]>threshold for x in tr]);sc=StandardScaler().fit(X);model=LogisticRegression(C=.2).fit(sc.transform(X),y);p=model.predict_proba(sc.transform([x[1] for x in te]))[:,1];a=np.array([x[2][0]>threshold for x in te]);b=float(np.mean((p-a)**2));b0=float(np.mean((y.mean()-a)**2));skill=1-b/max(b0,1e-9)
        return {'status':'ok' if skill>0 else 'no_skill','rain_threshold_mm':threshold,'brier':b,'skill':skill,'train':len(tr),'test':len(te),'probability':float(model.predict_proba(sc.transform([features(ref)]))[0,1]) if skill>0 else None,'coefficients':dict(zip(['Z500 Levant','MSLP Levant','Q850 Levant','T850 advection','Q850*u850 Med','Jet wide'],model.coef_[0].tolist()))}
    except Exception as e:return {'status':'error','error':str(e)[:180]}
if __name__=='__main__':main()
