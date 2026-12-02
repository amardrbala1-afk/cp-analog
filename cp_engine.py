"""Operational cloud producer; GitHub runner only. Output contains real data or explicit errors."""
import argparse, json, os, re, time, hashlib, io, tempfile, signal, resource
from contextlib import contextmanager
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
from urllib.parse import urljoin
import numpy as np
import pandas as pd
import xarray as xr
import requests
from cp_core import *
WB='gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr'
AR='gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
ARCH='https://archive-api.open-meteo.com/v1/archive';SEASON='https://seasonal-api.open-meteo.com/v1/seasonal';IFS='https://api.open-meteo.com/v1/ecmwf'
CACHE=Path('.v3_cache');CACHE.mkdir(exist_ok=True)
POINTS=[(float(a),float(b)) for a in [30,31.5,33,34.5,36,37.5] for b in [33,34.5,36,37.5,39,40.5]]
# compact medium-range comparison points, not full upper forecast grids
FP=[(60,-30),(45,-30),(60,10),(45,10),(55,40),(40,30),(35,35),(30,35),(45,50)]
WPTS=POINTS+FP
SESSION=requests.Session(); SESSION.headers['User-Agent']='CP-ANALOG-research/5.0'
def log(*a):print(datetime.now(timezone.utc).strftime('%H:%M:%S UTC'),*a,flush=True)
def memory():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
@contextmanager
def deadline(seconds):
    # GitHub Linux runner: bound a whole index-source update, including retries.
    def expired(signum,frame):raise TimeoutError(f'Index source exceeded {seconds}s budget')
    old=signal.signal(signal.SIGALRM,expired)
    signal.alarm(seconds)
    try:yield
    finally:
        signal.alarm(0);signal.signal(signal.SIGALRM,old)
def http(url,params=None):
    for i in range(3):
        try:
            r=SESSION.get(url,params=params,timeout=(10,30));r.raise_for_status();return r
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
def archive_indices():
    """Update like-for-like sources. Reject incompatible history or stale data; retain bundled data."""
    status={}
    # One-time migration of observations only; no earlier engine or report is required.
    for path in (Path('data/cp_indices.json'),Path('data/v3_indices.json'),Path('data/indices_seed.json')):
        if path.exists():
            obj=json.loads(path.read_text());data=obj.get('series',obj);break
    else:raise RuntimeError('Missing climate archive. Upload data/indices_seed.json from the package.')
    def apply(k,rows,source):
        old=data[k];d={str(t)[:10]:float(v) for t,v in rows if np.isfinite(v) and abs(v)<90};old_dates=pd.date_range(old['start'],periods=len(old['values']),freq='D' if old['daily'] else 'MS');oldvalid={str(t.date()):v for t,v in zip(old_dates,old['values']) if v is not None};oldend=max(oldvalid)
        overlap=sorted(set(d)&set(oldvalid)); recent=overlap[-min(len(overlap),240):]
        if len(recent)<12 or np.median([abs(d[t]-oldvalid[t]) for t in recent])>(.5 if k.startswith('QBO') else .08):raise ValueError('Source definition/history mismatch')
        if max(d)<oldend:raise ValueError('Source older than bundled archive')
        # retain existing versions and append new records; revisions not silently merged
        merged={**oldvalid,**{t:v for t,v in d.items() if t>oldend}}
        ts=pd.date_range(old['start'],max(merged),freq='D' if old['daily'] else 'MS');data[k]={**old,'values':[merged.get(str(t.date())) for t in ts]};status[k]={'state':'checked','last':max(merged),'source':source}
    def group(keys,fn):
        log('Index update START',','.join(keys))
        try:
            with deadline(40):fn()
            log('Index update DONE',','.join(keys),{k:status.get(k,{}).get('state','bundled') for k in keys})
        except Exception as e:
            log('Index fallback',','.join(keys),str(e)[:200])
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
        self.wb=self.open(WB)
        self.ar=self.open(AR)
    @staticmethod
    def open(url):
        log('Opening archive',url,'peak RSS MB',memory())
        ds=xr.open_zarr(url,storage_options={'token':'anon'},chunks=None);start=ds.attrs.get('valid_time_start');stop=ds.attrs.get('valid_time_stop_era5t',ds.attrs.get('valid_time_stop'))
        if start and stop:ds=ds.sel(time=slice(start,stop))
        log('Archive opened',str(ds.indexes['time'][0]),str(ds.indexes['time'][-1]),'peak RSS MB',memory())
        return ds
    def source(self,times,key):
        var,lev,*_=SPECS[key]
        for ds in [self.wb,self.ar]:
            if var in ds and (lev is None or lev in ds.level.values) and pd.Timestamp(times[0])>=ds.indexes["time"][0] and pd.Timestamp(times[-1])<=ds.indexes["time"][-1]:return ds
        raise KeyError(key+' not in archive or time range')
    def extract(self,key,times,pts):
        var,lev,div,*_=SPECS[key];ds=self.source(times,key);a=ds[var]
        if lev is not None:a=a.sel(level=lev)
        lat=np.array([x[0] for x in pts]);lon=np.array([x[1] for x in pts]);lon=lon%360 if ds.longitude.values.min()>=0 else lon
        # Use one time/pressure slice at a time; never build a Dask graph over the archive.
        # Index with the same nearest-grid rule as the original paired selection.
        iy=ds.indexes['latitude'].get_indexer(lat,method='nearest');ix=ds.indexes['longitude'].get_indexer(lon,method='nearest')
        rows=[]
        for t in times:
            field=a.sel(time=t).transpose('latitude','longitude').load().values
            rows.append(field[iy,ix]/div)
        return np.asarray(rows)
    def fingerprint(self,anchor,lag):
        times=pd.date_range(pd.Timestamp(anchor)-pd.Timedelta(days=12+lag)+pd.Timedelta(hours=12),periods=7,freq='D');raw={r:{} for r in REGIONS};omitted=[]
        for k in CORE+['SP','SST','SNOW','PV']:
            regs=['polar'] if k in ['Z10','U10'] else ['wide','med','levant'];pts=list(dict.fromkeys(p for r in regs for p in grid_points(r)));idx={p:i for i,p in enumerate(pts)}
            try:
                log('Field',anchor,k,'points',len(pts),'peak RSS MB',memory())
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


def main():
    p=argparse.ArgumentParser();p.add_argument('--issue',default='');p.add_argument('--gap',type=int,default=1);p.add_argument('--horizon',type=int,default=30);p.add_argument('--shift',type=int,choices=[0,7,14],default=0);p.add_argument('--settings',default='{}');a=p.parse_args();issue=a.issue or datetime.now(timezone.utc).date().isoformat();date.fromisoformat(issue)
    if issue>datetime.now(timezone.utc).date().isoformat() or not 1<=a.gap<=15 or not 7<=a.horizon<=60 or yearof(issue)<2000:raise ValueError('Invalid analysis dates')
    config=normalize_config(json.loads(a.settings));series,updates=archive_indices();dump({'series':series,'status':updates},'data/cp_indices.json');reader=Reader();ref=None
    for lag in (0,3,7,14,21,28):
        try:ref,omitted=reader.fingerprint(issue,lag);break
        except (ValueError,KeyError,IndexError) as e:log('Reference unavailable',lag,str(e)[:180])
    if ref is None:raise RuntimeError('No real reference fields available')
    pool={};weather={};bases={};errors={};shifts=list(range(-a.shift,a.shift+1,7)) if a.shift else [0]
    for y in range(1979,yearof(issue)):
        for sh in shifts:
            t=dateshift(seasonal_date(issue,y),sh)
            if dateshift(t,a.gap+a.horizon-1)>=dateshift(issue,-15):continue
            try:
                def produce():
                    q,_=reader.fingerprint(t,lag);return {r:{k:arrjson(v) for k,v in x.items()} for r,x in q.items()}
                raw=cached('fp3a|'+t+'|'+str(lag),produce);pool[t]=Fingerprint(t,{r:{k:np.asarray(v,float) for k,v in x.items()} for r,x in raw.items()});bases[t]=(y,sh)
            except Exception as e:errors[t]={'physical':str(e)[:220]};continue
            try:weather[t]=history(t,a.gap,a.horizon)
            except Exception as e:errors.setdefault(t,{})['weather']=str(e)[:220]
    if len(set(y for y,_ in bases.values()))<25:raise RuntimeError('Insufficient historical seasons')
    rows=scores(ref,pool,series,issue,bases,detail=True);cases=[]
    for t,(y,sh) in bases.items():
        if y<2000 or t not in weather:continue
        sub={d:f for d,f in pool.items() if bases[d][0]<y and dateshift(d,a.gap+a.horizon-1)<t}
        if len(set(bases[d][0] for d in sub))<15:continue
        log('Rolling test',t,len(sub));cases.append({'issue':t,'year':y,'rows':scores(pool[t],sub,series,t,bases,detail=bool(config))})
    val=validate(cases,weather,a.horizon);automatic=operational(rows,weather,val,a.horizon);forecast=manual_forecast(rows,weather,a.horizon,config,automatic);mv=manual_verification(cases,weather,a.horizon,config)
    for r in rows:r['values']={target:{wid:member_value(weather,r['anchor'],target,b0,b1) for wid,b0,b1 in windows(a.horizon)} for target in ('rain','temp')}
    report={'schema':'cp-analog-v5','version':'5.0.0','issue':issue,'start':dateshift(issue,a.gap),'gap':a.gap,'horizon':a.horizon,'lag':lag,'reference_start':dateshift(issue,-12-lag),'reference_end':dateshift(issue,-6-lag),'generated_at':datetime.now(timezone.utc).isoformat(),'coverage':{'seasons':len(set(y for y,_ in bases.values())),'anchors':len(rows),'weather':len(weather),'hindcasts':len(cases),'shift':a.shift},'rows':rows,'automatic':automatic,'forecast':forecast,'settings':config,'verification':val,'manual_verification':mv,'index_status':updates,'component_keys':MANUAL_KEYS,'errors':errors,'omitted_reference':omitted,'sources':[WB,AR,ARCH],'limitations':['ERA5 publication lag remains; no recent GFS splice','Reconstructed archives, not vintage index releases','Regional targets are area-weighted 36-point means','Holdout 2015+; seasonal window only; manual choices may be tuned by the user','Circulation and map skill not independently verified','Maps use 1991–2020; numeric baseline uses latest 30 available earlier seasons']}
    dump(report,'data/cp_latest.json');log('CP-ANALOG 5 report',report['coverage'])
if __name__=='__main__':main()
