"""V4 orchestration on top of the proven V3 archive adapters. Never overwrites V3."""
import argparse,json,re,os
from datetime import date,datetime,timezone
from pathlib import Path
import numpy as np
from v3_engine import Fingerprint,dateshift,seasonal_date,yearof
from v3_cloud import Reader, history, cached, arrjson, dump, log, WB, AR
from v4_engine import scores,validate,operational,choose,regime_features

def load_series():
    bundled=json.loads(re.search(r'<script[^>]*id="data"[^>]*>(.*?)</script>',Path('index.html').read_text(),re.S)[1])
    if Path('data/v3_indices.json').exists():
        old=json.loads(Path('data/v3_indices.json').read_text())['series']
        for k,v in old.items():
            if k in bundled and v['start']==bundled[k]['start'] and v['daily']==bundled[k]['daily'] and len(v['values'])>=len(bundled[k]['values']):bundled[k]=v
    return bundled

def main():
    p=argparse.ArgumentParser();p.add_argument('--shift',type=int,choices=[0,7,14],default=0);p.add_argument('--report',default='data/v3_latest.json');p.add_argument('--out',default='data/v4_latest.json');a=p.parse_args()
    v3=json.loads(Path(a.report).read_text());assert v3['schema']=='cp-analog-v3';issue=v3['issue'];gap=int(v3['gap']);horizon=int(v3['horizon']);lag=int(v3['lag']);start=dateshift(issue,gap)
    if date.fromisoformat(issue)>datetime.now(timezone.utc).date():raise ValueError('Future issue not allowed')
    log('V4 source report',issue,'lag',lag,'gap',gap,'horizon',horizon,'shift',a.shift)
    series=load_series(); reader=Reader(); errors={};pool={};weather={};bases={}
    def fingerprint(t):
        # Reuse V3 cache when the date and lag match, never synthesize missing values.
        def compute():
            q,_=reader.fingerprint(t,lag);return {r:{k:arrjson(v) for k,v in x.items()} for r,x in q.items()}
        raw=cached('fp3a|'+t+'|'+str(lag),compute)
        return Fingerprint(t,{r:{k:np.asarray(v,float) for k,v in x.items()} for r,x in raw.items()})
    # Recompute reference with the exact V3 lag. Do not silently change it.
    ref,omitted=reader.fingerprint(issue,lag)
    shifts=list(range(-a.shift,a.shift+1,7)) if a.shift else [0]
    for y in range(1979,yearof(issue)):
        for sh in shifts:
            t=dateshift(seasonal_date(issue,y),sh)
            if dateshift(t,gap+horizon-1)>=issue:continue
            log('V4 historical',t,'season',y,'shift',sh)
            try:pool[t]=fingerprint(t);bases[t]=(y,sh)
            except Exception as e:errors[t]={'fingerprint':str(e)[:220]};continue
            try:weather[t]=v3.get('weather',{}).get(t) or history(t,gap,horizon)
            except Exception as e:errors.setdefault(t,{})['weather']=str(e)[:220]
    if len(set(y for y,_ in bases.values()))<25:raise RuntimeError('Fewer than 25 seasons; previous report retained')
    rows=scores(ref,pool,series,issue,bases);cases=[]
    for t,(y,sh) in bases.items():
        if y<2000 or t not in weather:continue
        sub={d:f for d,f in pool.items() if bases[d][0]<y and dateshift(d,gap+horizon-1)<t}
        if len(set(bases[d][0] for d in sub))<15:continue
        log('V4 rolling hindcast',t,'candidates',len(sub))
        cases.append({'issue':t,'year':y,'rows':scores(pool[t],sub,series,t,bases)})
    val=validate(cases,weather,horizon);forecast=operational(rows,weather,val,horizon)
    # Current numerical guidance is shown separately, never used in validated weights without vintage reforecasts.
    future=[r for r in v3['rows'] if r.get('costs',{}).get('future') is not None]
    future=sorted(future,key=lambda r:r['costs']['future'])[:10]
    report={'schema':'cp-analog-v4','version':'4.0.0','issue':issue,'start':start,'gap':gap,'horizon':horizon,'lag':lag,'reference_start':v3['reference_start'],'reference_end':v3['reference_end'],'generated_at':datetime.now(timezone.utc).isoformat(),'coverage':{'seasons':len(set(y for y,_ in bases.values())),'anchors':len(pool),'weather':len(weather),'hindcasts':len(cases),'shift':a.shift},'forecast':forecast,'verification':val,'errors':errors,'omitted_reference':omitted,'index_status':v3.get('index_status',{}),'future_guidance':{'sources':v3.get('future_sources',[]),'ranking':[{'year':r['year'],'anchor':r['anchor'],'cost':r['costs']['future']} for r in future],'note':'V3 numeric path; separate experimental guidance, not included in calibrated predictions'},'regime_reference':arrjson(regime_features(ref)),'regime_labels':['Greenland blocking fraction','Scandinavian blocking fraction','Western Russia blocking fraction','Eastern Mediterranean minimum MSLP','Pressure contrast','Regional trough contrast','Atlantic jet latitude','Atlantic jet max speed'],'sources':[WB,AR,'Open-Meteo ERA5','V3 climate archive'],'map_status':'separate job','limitations':['ERA5 reference has the same lag as V3; no GFS splice','Weather target is area-weighted 36-point regional mean','Only the selected seasonal window and optional offsets are tested; overlapping dates grouped by season','Training uses reconstructed archive, not vintage index releases','Current IFS/EC46 excluded from verified forecasts','Circulation maps are experimental; no independent Z500 skill score','Holdout used as operational safety gate, so a future independent evaluation is needed for gated policy']}
    dump(report,a.out);log('V4 report written',a.out,report['coverage'])
if __name__=='__main__':main()
