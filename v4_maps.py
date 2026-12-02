"""Real ensemble fields from WeatherBench2 ERA5, at native grid spacing; no interpolation."""
import argparse,json,hashlib,os
from pathlib import Path
from datetime import date,timedelta
import numpy as np
import pandas as pd
import xarray as xr
from v3_engine import dateshift,seasonal_date
from v4_engine import windows

WB_LOW='gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr'
WB_HIGH='gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr'
FIELDS={'z500':('geopotential',500,1/9.80665,0,'Z500 geopotential height','m','circulation'), 't850':('temperature',850,1,-273.15,'850 hPa temperature','°C','temp'),'mslp':('mean_sea_level_pressure',None,.01,0,'Mean sea-level pressure','hPa','circulation'),'rain':('total_precipitation_24hr',None,1000,0,'Accumulated precipitation','mm','rain'),'t2m':('2m_temperature',None,1,-273.15,'2 m temperature','°C','temp'), 'jet':('wind_speed',300,1,0,'300 hPa wind speed','m/s','circulation'), 'ivt':('integrated_vapor_transport',None,1,0,'Integrated vapor transport','kg/m/s','rain')}
BOUNDS={'europe':(-60,60,20,75),'levant':(29,44,27,40)}

def periods(n):return windows(n)
def ensemble_stats(members,climate,weights,key):
    """Calculate period-level climatology and spread from real complete member grids."""
    m=np.asarray(members,float);c=np.asarray(climate,float);w=np.asarray(weights,float);w=w/w.sum()
    if m.ndim!=3 or c.ndim!=3 or m.shape[1:]!=c.shape[1:] or not np.isfinite(m).all() or not np.isfinite(c).all():raise ValueError('Incomplete or misaligned grids')
    mean=np.einsum('n,nij->ij',w,m);mu=c.mean(axis=0);sig=c.std(axis=0,ddof=1);delta=mean-mu
    z=np.divide(delta,sig,out=np.full_like(delta,np.nan),where=sig>1e-5)
    spread=np.sqrt(np.einsum('n,nij->ij',w,(m-mean)**2));out={'raw':mean,'anomaly':delta,'standard':z,'spread':spread}
    if key=='rain':
        out['percent']=np.divide(delta*100,mu,out=np.full_like(delta,np.nan),where=mu>=1.0)
        out['percentile']=100*((c<mean).sum(axis=0)+.5*(c==mean).sum(axis=0))/len(c)
    return out

class MapReader:
    def __init__(self,ds,domain,res,cache):
        self.ds=ds; self.domain=domain;self.res=res;self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True)
        x0,x1,y0,y1=BOUNDS[domain];lon=(ds.longitude.values+180)%360-180;lat=ds.latitude.values
        ix=np.flatnonzero((lon>=x0-res)&(lon<=x1+res));iy=np.flatnonzero((lat>=y0-res)&(lat<=y1+res));self.ix=ix[np.argsort(lon[ix])];self.iy=iy[np.argsort(lat[iy])];self.lon=lon[self.ix];self.lat=lat[self.iy]
        if len(self.ix)<3 or len(self.iy)<3 or not np.allclose(np.diff(self.lon),res,atol=.001) or not np.allclose(np.diff(self.lat),res,atol=.001):raise ValueError('Unexpected map grid spacing')
    def daily(self,key,start,n):
        var,lev,scale,offset,*_=FIELDS[key];path=self.cache/(hashlib.sha256(f'v4m1|{key}|{self.domain}|{self.res}|{start}|{n}'.encode()).hexdigest()+'.npz')
        if path.exists():
            with np.load(path) as z: return z['x']
        if var not in self.ds:raise KeyError(var+' missing')
        a=self.ds[var]
        if lev is not None:a=a.sel(level=lev)
        # End-of-period accumulation: midnight of the following day. Other fields sampled at 12 UTC,
        # except 2m temperature which is the average of four equally spaced 6h samples.
        base=pd.Timestamp(start);days=[]
        for i in range(n):
            t=base+pd.Timedelta(days=i);hours=[24] if key=='rain' else [0,6,12,18] if key=='t2m' else [12];frames=[]
            for h in hours:
                stamp=t+pd.Timedelta(hours=h)
                # Load one time/level at a time, then extract real grid subset.
                f=a.sel(time=stamp).transpose('latitude','longitude').load().values
                frames.append(f[np.ix_(self.iy,self.ix)]*scale+offset)
            x=np.mean(frames,axis=0)
            if key=='rain':x=np.maximum(x,0)
            if not np.isfinite(x).all():raise ValueError(f'Nonfinite {key} at {t.date()}')
            days.append(x.astype('float32'))
        out=np.stack(days);tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,x=out);tmp.replace(path);return out

def render(path,lon,lat,grid,key,mode,domain,res,issue,start,end,nmembers,nbase,mass):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm
    from mpl_toolkits.basemap import Basemap
    from PIL import Image
    title,unit=FIELDS[key][4:6];styles={'raw':('viridis',None,unit,'Field'), 'anomaly':('BrBG' if key=='rain' else 'RdBu_r',None,unit,'Anomaly'),'standard':('BrBG' if key=='rain' else 'RdBu_r',[-3,-2,-1.5,-1,-.5,0,.5,1,1.5,2,3],'σ','Standardized anomaly'),'spread':('magma',None,unit,'Ensemble spread'),'percent':('BrBG',[-100,-75,-50,-25,-10,0,10,25,50,75,100],'%','Anomaly vs normal'),'percentile':('BrBG',[0,10,20,30,40,50,60,70,80,90,100],'%','Historical percentile')}
    cmap,levels,units,kind=styles[mode];finite=grid[np.isfinite(grid)]
    if finite.size<3:raise ValueError('Map not defined at enough grid cells')
    if levels is None:
        if mode=='anomaly':
            floor={'z500':20,'mslp':2,'t850':1,'t2m':1,'rain':5,'jet':3,'ivt':30}[key];mx=max(floor,float(np.nanpercentile(abs(finite),98)));levels=np.linspace(-mx,mx,13)
        elif mode=='spread' or key=='rain':levels=np.linspace(0,max(1,float(np.nanpercentile(finite,99))),12)
        else:
            lo,hi=float(np.nanpercentile(finite,1)),float(np.nanpercentile(finite,99));levels=np.linspace(lo,hi if hi>lo else lo+1,13)
    fig=plt.figure(figsize=(13.5,10.8),dpi=100,facecolor='#0d1a29');ax=fig.add_axes([.07,.18,.86,.66]);ax.set_facecolor('#233244');x0,x1,y0,y1=BOUNDS[domain];m=Basemap(projection='cyl',llcrnrlon=x0,urcrnrlon=x1,llcrnrlat=y0,urcrnrlat=y1,resolution='i' if domain=='levant' else 'l',ax=ax)
    X,Y=np.meshgrid(lon,lat);palette=plt.get_cmap(cmap).copy();palette.set_bad('#354559');im=(m.pcolormesh(X,Y,np.ma.masked_invalid(grid),shading='nearest',cmap=palette,norm=BoundaryNorm(levels,palette.N,clip=True),latlon=True,zorder=1) if key=='rain' else m.contourf(X,Y,np.ma.masked_invalid(grid),levels=levels,cmap=palette,extend='both',latlon=True,zorder=1))
    if key in ('z500','mslp') and mode=='raw' and np.ptp(finite)>0:
        step=60 if key=='z500' else 4;cs=m.contour(X,Y,grid,levels=np.arange(np.floor(finite.min()/step)*step,np.ceil(finite.max()/step)*step+step,step),colors='#202c3b',linewidths=.8,latlon=True,zorder=2);ax.clabel(cs,inline=True,fmt='%d',fontsize=8)
    m.drawcoastlines(color='#f4f5f3',linewidth=.9,zorder=4);m.drawcountries(color='#cfd9df',linewidth=.55,zorder=4)
    s=5 if domain=='europe' else 2;m.drawparallels(np.arange(-90,91,s),labels=[1,0,0,0],color='#c1cbd4',linewidth=.25,dashes=[2,3],fontsize=9,textcolor='#cfdae3');m.drawmeridians(np.arange(-180,181,s),labels=[0,0,0,1],color='#c1cbd4',linewidth=.25,dashes=[2,3],fontsize=9,textcolor='#cfdae3')
    fig.text(.07,.95,'CLIMATE PLANET  /  CP-ANALOG V4',color='#57d6c6',fontsize=16,weight='bold');fig.text(.07,.903,f'{title}  |  {kind}',color='white',fontsize=24,weight='bold');fig.text(.07,.865,f'{domain.upper()}  •  {start} to {end} UTC  •  issue {issue}',color='#b9c8d4',fontsize=12)
    cb=fig.colorbar(im,cax=fig.add_axes([.19,.125,.62,.022]),orientation='horizontal',extend='both');cb.ax.tick_params(labelsize=9,colors='white');cb.set_label(units,color='white',fontsize=11);cb.outline.set_edgecolor('#aab9c6')
    fig.text(.07,.073,f'ERA5 / WeatherBench2  •  {res:g}° grid  •  {nmembers} members  •  retained weight {mass:.0%}  •  normal 1991–2020 ({nbase} years)',color='#c8d5df',fontsize=10)
    fig.text(.07,.041,'Analog composite; contours are display interpolation only.  |  Copernicus Climate Change Service information.',color='#9eafbe',fontsize=10)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=100,facecolor=fig.get_facecolor());plt.close(fig)
    # Quantize only the PNG display colors, never the scientific arrays.
    with Image.open(path) as image: image.convert('RGB').quantize(colors=256).save(path,optimize=True)

def build(report,key,domain,res,output,cache):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);entries=[];errors={};target=FIELDS[key][-1];n=report['horizon'];issue=report['issue'];gap=report['gap'];src=WB_HIGH if res==.25 else WB_LOW
    ds=xr.open_zarr(src,storage_options={'token':'anon'},chunks=None);reader=MapReader(ds,domain,res,cache)
    baseline={}
    for y in range(1991,2021):
        t=dateshift(seasonal_date(issue,y),gap)
        try:baseline[y]=reader.daily(key,t,n)
        except Exception as e:errors[f'normal {y}']=str(e)[:180]
        print('Map normal',key,domain,y,flush=True)
    if len(baseline)<25:raise RuntimeError('Fewer than 25 complete climatology years')
    rows_by_period=report['forecast'][target]; needed={}
    for wid,a,b in periods(n):
        obj=rows_by_period['full'] if target=='circulation' else rows_by_period[wid];members=obj.get('members',obj.get('analogs',[]))
        for m in members:needed[m['anchor']]=m
    vals={}
    for t in sorted(needed):
        sy=dateshift(t,gap);yr=int(t[:4]);base=dateshift(seasonal_date(issue,yr),gap)
        try:vals[t]=baseline[yr] if yr in baseline and sy==base else reader.daily(key,sy,n)
        except Exception as e:errors[f'member {t}']=str(e)[:180]
        print('Map member',key,domain,t,flush=True)
    for wid,a,b in periods(n):
        obj=rows_by_period['full'] if target=='circulation' else rows_by_period[wid];members=obj.get('members',obj.get('analogs',[]));ret=[m for m in members if m['anchor'] in vals];mass=sum(m['weight'] for m in ret)
        if mass<.70 or len(ret)<3:errors[wid]='Insufficient real member coverage';continue
        aggregate=lambda x:x[a:b].sum(axis=0) if key=='rain' else x[a:b].mean(axis=0)
        cs=[aggregate(v) for v in baseline.values()];ms=[aggregate(vals[m['anchor']]) for m in ret];stats=ensemble_stats(ms,cs,[m['weight'] for m in ret],key)
        start=dateshift(report['start'],a);end=dateshift(report['start'],b-1)
        for mode,grid in stats.items():
            name=f'{domain}_{key}_{wid}_{mode}.png'
            try:
                render(output/name,reader.lon,reader.lat,grid,key,mode,domain,res,issue,start,end,len(ret),len(cs),mass)
                entries.append({'file':name,'region':domain,'field':key,'period':wid,'mode':mode,'start':start,'end':end,'resolution':res,'members':len(ret),'mass':mass,'normal_years':len(cs),'normal_year_list':sorted(baseline),'target':target})
            except Exception as e:errors[f'{wid}/{mode}']=str(e)[:180]
    return {'issue':issue,'field':key,'region':domain,'entries':entries,'errors':errors,'source':src}

def main():
    p=argparse.ArgumentParser();p.add_argument('--report',default='data/v4_latest.json');p.add_argument('--field',choices=FIELDS,required=True);p.add_argument('--region',choices=BOUNDS,required=True);p.add_argument('--resolution',type=float,choices=[.25,1.5],default=1.5);p.add_argument('--output',default='v4_maps_out');p.add_argument('--cache',default='.v4_map_cache');a=p.parse_args();report=json.loads(Path(a.report).read_text());out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    try:r=build(report,a.field,a.region,a.resolution,out,a.cache)
    except Exception as e:r={'issue':report['issue'],'field':a.field,'region':a.region,'entries':[],'errors':{'job':str(e)[:300]}};print('Map unavailable:',e,flush=True)
    (out/f'{a.region}_{a.field}.json').write_text(json.dumps(r,allow_nan=False),encoding='utf8')
if __name__=='__main__':main()
