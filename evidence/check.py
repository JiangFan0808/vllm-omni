import json,hashlib,statistics,subprocess,zipfile
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
r=json.loads((root/'raw.json').read_text())
assert all(all(row['match']) for row in r['runs'])
for sec,n in [(5,1),(5,2),(10,1),(15,1)]:
    data=[row for row in r['runs'] if row['seconds']==sec and row['concurrency']==n and row['pair']>=0]
    out=[]
    for mode in [False,True]:
        rows=[row for row in data if row['parallel']==mode]
        assert [row['pair'] for row in rows]==list(range(20))
        ms=[m for row in rows for m in row['ms']]
        out.append([*np.percentile(ms,[50,95]),1000*n/statistics.mean(row['batch_ms'] for row in rows)])
    print(sec,n,np.round(out,2).tolist(),'p50 reduction %',round(100*(1-out[1][0]/out[0][0]),2),
          'paired wins',sum(data[i+int(data[i]['parallel'])]['batch_ms']>data[i+int(not data[i]['parallel'])]['batch_ms'] for i in range(0,40,2)))
def digest(data):
    return hashlib.sha256(data).hexdigest()
with zipfile.ZipFile(root/'inputs.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for sec in [5,10,15]:
        z.write(root/f'input-{sec}s.wav',f'input-{sec}s.wav')
for sec in [5,10,15]:
    for mode in ['serial','parallel']:
        name=f'{mode}-{sec}s.mp4'
        assert digest((root/name).read_bytes())==r['outputs'][name]['sha256']
        subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-y','-i',str(root/name),'-map','0:v','-pix_fmt','rgb24','-f','hash','-hash','sha256',str(root/f'{mode}-{sec}s.rgbhash'),'-map','0:a','-c:a','pcm_s16le',str(root/f'{mode}-{sec}s.wav')],check=True)
    assert r['outputs'][f'serial-{sec}s.mp4']==r['outputs'][f'parallel-{sec}s.mp4']
    for ext in ['rgbhash','wav']:
        assert (root/f'serial-{sec}s.{ext}').read_bytes()==(root/f'parallel-{sec}s.{ext}').read_bytes()
    print(sec,'matched',r['outputs'][f'serial-{sec}s.mp4'])

