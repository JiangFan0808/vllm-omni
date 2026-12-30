# Sensitivity check using the PR benchmark's random RGB workload.
from pathlib import Path
exec((Path(__file__).parent/'run.py').read_text().split('with ThreadPoolExecutor(2) as pool:')[0])
sec=5
frames=np.random.default_rng(sec).integers(0,256,(sec*24,360,640,3),dtype=np.uint8)
t=np.arange(sec*rate,dtype=np.float32)/rate
audio=np.stack([0.2*np.sin(2*np.pi*hz*t) for hz in (220,330)])
for rep in range(-1,10):
    for par in ([False,True] if rep%2==0 else [True,False]):
        ms,data=encode(0,par)
        report['runs'].append(dict(pair=rep,parallel=par,ms=ms,sha256=sha(data)))
        print(rep,par,ms,flush=True)
assert len({row['sha256'] for row in report['runs']})==1
(dest/'noise.json').write_text(json.dumps(report,indent=2))
for c in converters:
    c.shutdown()


