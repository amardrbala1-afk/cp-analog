import unittest,json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from cp_core import REGIONS,Fingerprint
from cp_core import *

class EngineTests(unittest.TestCase):
    def test_choose_distinct_seasons(self):
        rows=[{'year':y,'anchor':a,'shift':s,'costs':{'rain':{'physical':d}}} for y,a,s,d in [(1980,'1980-12-01',0,.1),(1980,'1980-12-08',7,0),(1981,'1981-12-01',0,.3),(1982,'1982-12-01',0,.4),(1983,'1983-12-01',0,None)]]
        r=choose(rows,'rain','physics');self.assertEqual(len(r),3);self.assertEqual(r[0]['anchor'],'1980-12-01');self.assertAlmostEqual(sum(x['weight'] for x in r),1)
    def test_windows_and_short_last_period(self):
        self.assertEqual(windows(30)[-1],('w5',28,30))
    def test_blend(self):
        a=[{'anchor':'a','weight':1}];b=[{'anchor':'a','weight':.5},{'anchor':'b','weight':.5}];r=mixed(a,b,.5);self.assertAlmostEqual(r[0]['weight'],.75)
    def test_regime(self):
        p={}
        for r in ('wide','med'):
            la,lo=REGIONS[r];shape=(7,len(la),len(lo));p[r]={'Z500':np.broadcast_to(5500+la[None,:,None]*2,shape).copy(),'MSLP':np.full(shape,1015.),'JET':np.full(shape,30.)}
        v=regime_features(p);self.assertEqual(v.shape,(7,8));self.assertTrue(np.isfinite(v).all());self.assertTrue(np.allclose(regime_losses(p,[p,p]),0))
    def test_missing_field_penalized_not_free(self):
        rng=np.random.default_rng(4);shape=(7,len(REGIONS['levant'][0]),len(REGIONS['levant'][1]));x=rng.normal(size=shape)+5500;ids=[f'{y}-12-02' for y in range(1980,1992)];p={i:{'levant':{'Z500':x+rng.normal(size=shape)}} for i in ids};p[ids[-1]]={'levant':{}};l=finite_loss({'levant':{'Z500':x}},p,ids,'levant','Z500',2000);self.assertIsNotNone(l);self.assertTrue(np.isnan(l[-1]));self.assertTrue(np.isfinite(l[:-1]).all())
    def test_season_balanced_validation(self):
        weather={};cases=[];allrows=[]
        for y in range(1979,2026):
            for s in [0,7]:
                a=f'{y}-12-{2+s:02d}';weather[a]={'rain':[[1+y%4]*36]*7,'temp':[[7+y%3]*36]*7};allrows.append({'anchor':a,'year':y,'shift':s,'costs':{t:{k:float(((y%4)-1)**2+.01) for k in ['simple','climate','physical','regime']} for t in TARGETS}})
        for y in range(2000,2026):
            for s in [0,7]:
                a=f'{y}-12-{2+s:02d}';prior=[]
                for r in allrows:
                    if r['year']>=y:continue
                    q={**r,'costs':{t:{k:float((r['year']%(4 if t=='rain' else 3)-y%(4 if t=='rain' else 3))**2+.01) for k in ['simple','climate','physical','regime']} for t in TARGETS}};prior.append(q)
                cases.append({'issue':a,'year':y,'rows':prior})
        v=validate(cases,weather,7);self.assertEqual(v['rain']['full']['test_seasons'],11);self.assertEqual(v['rain']['full']['test_cases'],22);self.assertEqual(v['rain']['full']['train_seasons'],15);self.assertGreater(v['rain']['full']['skill'],0)
        out=operational(allrows,weather,v,7);v['temp']['full']['skill']=-.01;out2=operational(allrows,weather,v,7);self.assertEqual(out['temp']['full']['alpha'],out2['temp']['full']['alpha']);json.dumps(out,allow_nan=False)
    def test_mjo_future_values_do_not_enter(self):
        d0=date(1979,1,1);end=date(2001,1,1);n=(end-d0).days+1
        vals=np.arange(n)*.13
        series={'RMM1':{'start':str(d0),'daily':True,'values':np.cos(vals).tolist()},'RMM2':{'start':str(d0),'daily':True,'values':np.sin(vals).tolist()}}
        issue='2000-12-02';anchors=['1980-12-02','1990-12-02'];a=mjo_cost(series,issue,anchors);i=(date.fromisoformat(issue)-d0).days
        for v in series.values():v['values'][i:]=[99.]*(n-i)
        self.assertEqual(a,mjo_cost(series,issue,anchors));self.assertEqual(len(a),2)
    def test_integrated_spatial_scores(self):
        rng=np.random.default_rng(8);raw={}
        for r in ('wide','med','levant','polar'):
            la,lo=REGIONS[r];shape=(7,len(la),len(lo));raw[r]={k:rng.normal(0,1,shape)+v for k,v in ([('Z10',30000),('U10',30)] if r=='polar' else [('Z500',5500),('MSLP',1015),('T850',280),('Q850',.005),('JET',30),('T2M',285)])}
        ids=[f'{y}-12-02' for y in range(1980,1995)];pool={i:Fingerprint(i,{r:{k:v.copy()+rng.normal(0,1,v.shape) for k,v in g.items()} for r,g in raw.items()}) for i in ids};pool[ids[0]]=Fingerprint(ids[0],raw)
        r=scores(Fingerprint('2000-12-02',raw),pool,{},'2000-12-02',{i:(int(i[:4]),0) for i in ids});self.assertTrue(np.isfinite(r[0]['costs']['rain']['physical']));self.assertLess(r[0]['costs']['rain']['physical'],r[1]['costs']['rain']['physical'])
    def test_crps(self):self.assertAlmostEqual(crps(np.array([1.,3.]),np.array([.5,.5]),2),.5)

class MapTests(unittest.TestCase):
    def test_standard_period_stats(self):
        from cp_maps import ensemble_stats
        m=np.array([np.full((2,2),10.),np.full((2,2),20.)]);c=np.array([np.full((2,2),5.),np.full((2,2),15.),np.full((2,2),25.)]);x=ensemble_stats(m,c,[.2,.8],'rain');self.assertTrue(np.allclose(x['raw'],18));self.assertTrue(np.allclose(x['anomaly'],3));self.assertTrue(np.allclose(x['standard'],.3));self.assertTrue(np.allclose(x['percent'],20))
    def test_precip_uses_following_midnight(self):
        from cp_maps import MapReader
        times=pd.date_range('2000-01-01',periods=12,freq='6h');lat=np.arange(27,41,1.5);lon=np.arange(28.5,45.1,1.5);v=np.broadcast_to(np.arange(12)[:,None,None]*.001,(12,len(lat),len(lon))).copy();ds=xr.Dataset({'total_precipitation_24hr':(('time','latitude','longitude'),v)},coords={'time':times,'latitude':lat,'longitude':lon})
        with tempfile.TemporaryDirectory() as d:
            r=MapReader(ds,'levant',1.5,d);x=r.daily('rain','2000-01-01',2);self.assertTrue(np.allclose(x[0],4));self.assertTrue(np.allclose(x[1],8))
    def test_daily_temperature_four_samples(self):
        from cp_maps import MapReader
        times=pd.date_range('2000-01-01',periods=8,freq='6h');lat=np.arange(27,41,1.5);lon=np.arange(28.5,45.1,1.5);v=np.broadcast_to(np.arange(8)[:,None,None]+273.15,(8,len(lat),len(lon))).copy();ds=xr.Dataset({'2m_temperature':(('time','latitude','longitude'),v)},coords={'time':times,'latitude':lat,'longitude':lon})
        with tempfile.TemporaryDirectory() as d:
            r=MapReader(ds,'levant',1.5,d);x=r.daily('t2m','2000-01-01',2);self.assertTrue(np.allclose(x[0],1.5));self.assertTrue(np.allclose(x[1],5.5))
class ManualTests(unittest.TestCase):
    def test_rank_and_weights(self):
        rows=[{'anchor':f'{y}-12-02','year':y,'shift':0,'components':{'rain':{'AO':float(i),'NAO':float(6-i)}}} for i,y in enumerate(range(1980,1987))]
        a=normalize_config({'rain':{'weights':{'AO':100},'k':3}})['rain'];b=normalize_config({'rain':{'weights':{'NAO':100},'k':3}})['rain'];x=manual_rank(rows,'rain',a);z=manual_rank(rows,'rain',b);self.assertEqual(x[0]['year'],1980);self.assertEqual(z[0]['year'],1986);self.assertAlmostEqual(sum(r['weight'] for r in x),1);self.assertEqual(x[0]['similarity'],100.)
        a['threshold']=99.;self.assertEqual(manual_rank(rows,'rain',a),[])
    def test_missing_and_exclusion(self):
        rows=[{'anchor':f'{y}-12-02','year':y,'shift':0,'components':{'rain':{'AO':.2,'NAO':None if y==1980 else .1}}} for y in range(1980,1986)]
        c=normalize_config({'rain':{'weights':{'AO':50,'NAO':50},'exclude':[1981]}})['rain'];x=manual_rank(rows,'rain',c);self.assertEqual(len(x),4);self.assertNotIn(1980,[r['year'] for r in x]);self.assertNotIn(1981,[r['year'] for r in x])
    def test_browser_cloud_parity(self):
        import subprocess
        rows=[{'anchor':f'{y}-12-02','year':y,'shift':0,'components':{'rain':{'AO':float(i)/2,'NAO':float(6-i)/3}}} for i,y in enumerate(range(1980,1987))];c=normalize_config({'rain':{'weights':{'AO':15,'NAO':85},'k':5,'bandwidth':.75}})['rain'];py=manual_rank(rows,'rain',c)
        js=json.loads(subprocess.check_output(['node','-e',"const {rank}=require('./cp-ui.js');let x=JSON.parse(process.argv[1]);console.log(JSON.stringify(rank(x.rows,'rain',x.c)))",json.dumps({'rows':rows,'c':c})],text=True));self.assertEqual([x['anchor'] for x in py],[x['anchor'] for x in js]);self.assertTrue(np.allclose([x['weight'] for x in py],[x['weight'] for x in js]))
if __name__=='__main__':unittest.main()
