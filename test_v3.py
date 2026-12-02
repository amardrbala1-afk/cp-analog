import unittest,json,re
from pathlib import Path
import numpy as np
from v3_engine import *
class Engine(unittest.TestCase):
    def test_physics(self):
        la,lo=REGIONS['levant'];rng=np.random.default_rng(22);shape=(7,len(la),len(lo));x=rng.normal(0,2,shape);pool={f'{y}-12-02':Fingerprint(f'{y}-12-02',{'levant':{'Z500':x+rng.normal(0,4,shape)}}) for y in range(1980,2000)};pool['1995-12-02']=Fingerprint('1995-12-02',{'levant':{'Z500':x.copy()}});ref=Fingerprint('2000-12-02',{'levant':{'Z500':x.copy()}});sc,fields=physical_scores(ref,pool);self.assertIn('Z500',fields['levant']);self.assertLess(sc['1995-12-02']['levant'],sc['1994-12-02']['levant']);self.assertTrue(all(v['levant']>=0 for v in sc.values()))
    def test_daily_tendency_and_area(self):
        la,lo=REGIONS['med'];rng=np.random.default_rng(8);x=rng.normal(0,3,(7,len(la),len(lo)));h=np.stack([x,x[::-1],x+4,x-2]);l=spatial_loss(x,h,[1990,1991,1992,1993],2000,'med','T850');self.assertAlmostEqual(l[0],0,places=8);self.assertGreater(l[1],l[0])
    def test_diagnostics(self):
        la,lo=REGIONS['levant'];shape=(7,len(la),len(lo));v=lambda x:np.full(shape,x,dtype=float);d=diag({'U300':v(3),'V300':v(4),'U850':v(5),'V850':v(0),'Q850':v(.005),'T850':v(280),'U500':v(0),'V500':v(0),'T500':v(250),'T700':v(270)},'levant');self.assertTrue(np.allclose(d['JET'],5));self.assertTrue(np.allclose(d['QFLUX_U'],.025));self.assertTrue(np.allclose(d['COLDADV'],0));self.assertTrue(np.isfinite(d['PV_PROXY']).all())
    def test_selection(self):
        rows=[{'year':y,'anchor':str(y),'costs':{'climate':c,'levant':p}} for y,c,p in [(1980,3,.1),(1981,1,1),(1982,2,3),(1983,1,None),(1980,5,.2),(1984,2,2)]];r=select(rows,{'climate':.1,'levant':.9},5);self.assertEqual(r[0]['year'],1980);self.assertEqual(len(r),4);self.assertAlmostEqual(sum(x['weight'] for x in r),1);self.assertNotIn(1983,[x['year'] for x in r]);self.assertEqual(select(rows,{'climate':1},3,.1),[])
    def test_archive_and_no_future(self):
        data=json.loads(re.search(r'<script[^>]*id="data"[^>]*>(.*?)</script>',Path('index.html').read_text(),re.S)[1]);self.assertEqual(len(data),32);issue='2026-12-02';anchors=[f'{y}-12-02' for y in range(1979,2026)];c,k=climate_scores(data,issue,anchors);self.assertGreaterEqual(len(k),15);self.assertGreater(sum(x is not None for x in c.values()),30)
        issue='2010-12-02';anchors=[f'{y}-12-02' for y in range(1979,2010)];before,_=climate_scores(data,issue,anchors)
        for s in data.values():
            if s['daily']:idx=(date.fromisoformat(issue)-date.fromisoformat(s['start'])).days
            else:idx=(2010-int(s['start'][:4]))*12+11-int(s['start'][5:7])+1
            for i in range(max(0,idx),len(s['values'])):s['values'][i]=42
        after,_=climate_scores(data,issue,anchors);self.assertEqual(before,after)
    def test_cloud_sampling_and_future(self):
        import pandas as pd
        import xarray as xr
        from v3_cloud import Reader,future_cost,FP
        dates=pd.date_range('2000-01-01',periods=2)
        vals=np.arange(2*1*3*4,dtype=float).reshape(2,1,3,4)*9.80665
        ds=xr.Dataset({'geopotential':(('time','level','latitude','longitude'),vals)},coords={'time':dates,'level':[500],'latitude':[30.,35.,40.],'longitude':[0.,30.,60.,330.]})
        r=Reader.__new__(Reader);r.wb=ds;r.ar=ds
        x=r.extract('Z500',dates,[(35,30),(40,-30)])
        self.assertTrue(np.allclose(x,[[5,11],[17,23]]))
        f={'ec46':{'offsets':[0],'mslp':[[1010]*len(FP)]},'ifs':{'Z500':[[5500]*len(FP)],'T850':[[275]*len(FP)]}}
        w={'mslp':[[1010]*45 for _ in range(7)]};u={'Z500':[[5500]*len(FP)],'T850':[[275]*len(FP)]}
        self.assertAlmostEqual(future_cost(f,w,u),0)
        u['Z500'][0][0]=None
        self.assertIsNone(future_cost(f,w,u))
    def test_verification(self):
        weather={};cases=[]
        for y in range(1979,2026):
            a=f'{y}-12-02';weather[a]={'rain':[[1+(y%4)]*36]*7,'temp':[[8+y%3]*36]*7};cases.append({'issue':a,'rows':[{'year':z,'anchor':f'{z}-12-02','shift':0,'costs':{k:float((z%4-y%4)**2+.1) for k in ['climate','wide','med','levant','polar']}} for z in range(1979,y)]})
        r=verify(cases,weather);self.assertEqual(r['status'],'ok');self.assertEqual(r['train'],15);self.assertEqual(r['test'],11);self.assertIn('probabilistic',r['metrics']);self.assertTrue(np.isfinite(r['metrics']['probabilistic']['crps']).all());json.dumps(r,allow_nan=False)
if __name__=='__main__':unittest.main()
