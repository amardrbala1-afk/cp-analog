"""Publish only complete maps from the exact core report; no stale map masquerading."""
import json,shutil
from pathlib import Path
r=json.loads(Path('core-report/v4_latest.json').read_text());issue=r['issue'];out=Path('data/v4_maps');incoming=Path('incoming');manifest={'schema':'cp-v4-maps','issue':issue,'report_generated_at':r['generated_at'],'entries':[],'errors':{}}
for region in ('europe','levant'):
    for field in ('z500','t850','mslp','rain','t2m','jet','ivt'):
        k=f'{region}_{field}';p=incoming/(k+'.json')
        if not p.exists():manifest['errors'][k]='No map artifact from this job';continue
        m=json.loads(p.read_text())
        if m.get('issue')!=issue:manifest['errors'][k]='Issue mismatch';continue
        if m.get('errors'):manifest['errors'][k]=m['errors']
        for e in m['entries']:
            name=e['file'];src=incoming/name
            if Path(name).name!=name or not name.endswith('.png') or not src.is_file():continue
            manifest['entries'].append(e)
if out.exists():shutil.rmtree(out)
out.mkdir(parents=True)
for e in manifest['entries']:shutil.copyfile(incoming/e['file'],out/e['file'])
(out/'manifest.json').write_text(json.dumps(manifest,allow_nan=False,separators=(',',':')))
print('Published',len(manifest['entries']),'maps; errors',len(manifest['errors']))
