"""Cloud worker: 7 daily 12 UTC samples, identical locations and levels.
No fake values. WeatherBench2 historical and ARCO ERA5 recent; coarse nearest-grid
sampling differs across sources. Run on an internet-enabled machine/CI.
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
WB='gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr'
AR='gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
SPECS={'Z500':('geopotential',500),'T850':('temperature',850),'U300':('u_component_of_wind',300),'V300':('v_component_of_wind',300),'U10':('u_component_of_wind',10),'Z10':('geopotential',10)}

def fingerprint(ds,anchor,keys=None):
    dates=pd.date_range(pd.Timestamp(anchor)-pd.Timedelta(days=12)+pd.Timedelta(hours=12),periods=7,freq='D')
    result={}
    for key,(var,level) in SPECS.items():
        if keys is not None and key not in keys: continue
        lats=np.arange(30,86,10) if level==10 else np.arange(20,81,10)
        lons=np.arange(-180,180,15) if level==10 else np.arange(-80,81,10)
        lon=ds.longitude.values
        lons=lons%360 if lon.min()>=0 else lons
        a=ds[var].sel(time=dates,level=level).sel(latitude=lats,longitude=lons,method='nearest').mean('time',skipna=False).transpose('latitude','longitude').load().values
        if not np.isfinite(a).all(): raise ValueError(f'incomplete {key} {anchor}')
        # JS normalizes each cell individually; no explicit area weighting.
        if key.startswith('Z'): a=a/9.80665
        if key=='T850': a=a-273.15
        result[key]=np.round(a.reshape(-1),4).tolist()
    return result

def open_store(url):
    ds=xr.open_zarr(url,storage_options={'token':'anon'},chunks=None)
    if 'valid_time_start' in ds.attrs and 'valid_time_stop' in ds.attrs:
        ds=ds.sel(time=slice(ds.attrs['valid_time_start'],ds.attrs.get('valid_time_stop_era5t',ds.attrs['valid_time_stop'])))
    return ds

def main():
    p=argparse.ArgumentParser();p.add_argument('--job');p.add_argument('--issue');p.add_argument('--anchors');p.add_argument('--out',default='cp_upper.json');a=p.parse_args()
    job=json.loads(Path(a.job).read_text()) if a.job else {'schema':'cp-job-v2','issue':a.issue,'anchors':a.anchors.split(',')}
    if job['schema']!='cp-job-v2':raise ValueError('Invalid job')
    issue=pd.Timestamp(job['issue']);anchors=list(dict.fromkeys(pd.Timestamp(t).strftime('%Y-%m-%d') for t in job['anchors']))
    if not 3<=len(anchors)<=30 or any(pd.Timestamp(x)>=issue for x in anchors):raise ValueError('invalid candidate anchors')
    wb=open_store(WB);ar=None
    def read(t):
        nonlocal ar
        d=pd.Timestamp(t)
        if ar is None:ar=open_store(AR)
        if d-pd.Timedelta(days=6)+pd.Timedelta(hours=12)<=pd.Timestamp(wb.time.values[-1]):
            keys=[k for k,(_,lev) in SPECS.items() if lev in wb.level.values]
            return {**fingerprint(wb,t,keys),**fingerprint(ar,t,[k for k in SPECS if k not in keys])}
        return fingerprint(ar,t)
   
    for offset in (0, 3, 7, 14, 21, 28):
        ref_date = (issue - pd.Timedelta(days=offset)).strftime('%Y-%m-%d')
        print('Trying reference:', ref_date, flush=True)
        try:
            ref = read(ref_date)
            break
        except (ValueError, KeyError) as e:
            if isinstance(e, ValueError) and not str(e).startswith('incomplete '):
                raise
            print(str(e), flush=True)
    else:
        raise RuntimeError('No complete ERA5 reference within 28 extra days')

    out = {}
    errors = {}
    for t in anchors:
        shifted = (pd.Timestamp(t) - pd.Timedelta(days=offset)).strftime('%Y-%m-%d')
        print('Reading', t, 'using', shifted, flush=True)
        try:
            out[t] = read(shifted)
        except Exception as e:
            errors[t] = str(e)

    if len(out) < 3:
        raise RuntimeError('Fewer than 3 complete fingerprints: ' + str(errors))

    Path(a.out).write_text(json.dumps({
        'schema': 'cp-field-v2',
        'issue': job['issue'],
        'reference': ref,
        'candidates': out,
        'errors': errors,
        'sources': [WB, AR],
        'extra_lag_days': offset,
        'reference_window_end': (issue - pd.Timedelta(days=6+offset)).strftime('%Y-%m-%d'),
        'sampling': '7 days at 12 UTC; same lag for reference and candidates'
    }, allow_nan=False))

if __name__ == '__main__':
    main()
