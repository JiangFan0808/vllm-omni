"""Run from the PR root: python evidence/run.py. Requires numpy and av."""
import sys, time, logging, types, hashlib, wave, io, json, threading, platform, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import av

dest = Path(__file__).resolve().parent
rev = '9f5821411246a5f641e9198f93a7ffc18359b784'
def sha(x):
    return hashlib.sha256(x).hexdigest()

# Load the two complete modules from this checkout without importing the model stack.
import importlib.util
def load(name, path, blob):
    data = Path(path).read_bytes().replace(b'\r\n', b'\n')
    assert hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest() == blob
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def stub(name, **kw):
    sys.modules[name] = types.SimpleNamespace(**kw)

stub('vllm.logger', init_logger=logging.getLogger)
stub('vllm', envs=None)
stub('torch', Tensor=type('Tensor', (), {}))
stub('PIL', Image=types.SimpleNamespace(Image=type('Image', (), {})), UnidentifiedImageError=ValueError)
stub('httpx')
stub('pybase64')
stub('vllm.multimodal.image', open_image=None)
stub('vllm.multimodal.video', VIDEO_LOADER_REGISTRY=types.SimpleNamespace(register=lambda name:lambda x:x),
     VideoBackend=object,VideoSourceMetadata=None, VideoTargetMetadata=None)
prefix='vllm_omni.entrypoints.openai.'
stub(prefix+'errors',InvalidInputReferenceError=ValueError)
stub(prefix+'media_input',MAX_AUDIO_INPUT_BYTES=0,MAX_IMAGE_INPUT_BYTES=0,MAX_VIDEO_INPUT_BYTES=0,
     decode_base64_media=None,download_media_bytes=None)
stub(prefix+'protocol.videos',FileImageReference=None,FileVideoReference=None,ImageReference=None,
     UrlImageReference=None,UrlVideoReference=None,VideoReference=None)
media=load('vllm_omni.diffusion.utils.media_utils','vllm_omni/diffusion/utils/media_utils.py','a1d9a9e4885b1c1a753b32fa949c425256e9267a')
api=load(prefix+'video_api_utils','vllm_omni/entrypoints/openai/video_api_utils.py','5175f1a380bb4b42d41bbb9da1af45f7ddc27c98')
original=media.mux_av_video_audio_bytes
local=threading.local()
def forced(*args,**kwargs):
    assert kwargs['parallel_audio'] is True
    kwargs['parallel_audio']=local.parallel
    local.called=True
    return original(*args,**kwargs)
media.mux_av_video_audio_bytes=forced
rate=32000
def inputs(sec):
    y,x=np.indices((360,640))
    scene=np.stack([x//3,y//2,(x+y)//4],axis=-1).astype('uint8')
    frames=np.empty((24*sec,360,640,3),dtype='uint8')
    for i,f in enumerate(frames):
        f[:]=scene
        a,b=(4*i)%560,(2*i)%280
        f[b:b+80,a:a+80]=[240,165,36]
    t=np.arange(sec*rate)/rate
    pcm=np.round(6500*np.sin(2*np.pi*np.array([[220],[330]])*t)).astype('<i2')
    with wave.open(str(dest/f'input-{sec}s.wav'),'wb') as w:
        w.setparams((2,2,rate,0,'NONE','NONE'))
        w.writeframes(pcm.T.tobytes())
    return frames,pcm.astype('float32')/32768

def encode(i,parallel):
    local.parallel=parallel
    local.called=False
    start=time.perf_counter_ns()
    data=api._encode_video_bytes(frames,fps=24,audio=audio,audio_sample_rate=rate,frame_converter=converters[i])
    ms=(time.perf_counter_ns()-start)/1e6
    assert local.called
    return ms,data

def decode(data):
    v,a=hashlib.sha256(),hashlib.sha256()
    count=samples=0
    with av.open(io.BytesIO(data)) as c:
        codecs=[s.codec_context.name for s in c.streams]
        for f in c.decode():
            if isinstance(f,av.VideoFrame):
                v.update(f.to_ndarray(format='rgb24').tobytes())
                count+=1
            else:
                a.update(f.to_ndarray().tobytes())
                samples+=f.samples
    assert count==24*sec and abs(samples-sec*rate)<1024
    return dict(codecs=codecs,frames=count,samples=samples,rgb_sha256=v.hexdigest(),audio_sha256=a.hexdigest())

report=dict(head=rev,python=platform.python_version(),os=platform.system(),logical=os.cpu_count(),
            numpy=np.__version__,av=av.__version__,libs=av.library_versions,outputs={},runs=[])
converters=[api._PlanarFrameConverter(max_workers=8) for _ in range(2)]
with ThreadPoolExecutor(2) as pool:
    for sec in [5,10,15]:
        frames,audio=inputs(sec)
        baseline=None
        for n in ([1,2] if sec==5 else [1]):
            for rep in range(-1,20):
                for par in ([False,True] if rep%2==0 else [True,False]):
                    start=time.perf_counter_ns()
                    if n==1:
                        res=[encode(0,par)]
                    else:
                        res=[j.result() for j in [pool.submit(encode,i,par) for i in range(n)]]
                    batch=(time.perf_counter_ns()-start)/1e6
                    name=('parallel' if par else 'serial')+f'-{sec}s.mp4'
                    if name not in report['outputs']:
                        data=res[0][1]
                        (dest/name).write_bytes(data)
                        report['outputs'][name]=dict(sha256=sha(data),**decode(data))
                    if baseline is None:
                        baseline=res[0][1]
                    row=dict(seconds=sec,concurrency=n,pair=rep,parallel=par,ms=[m for m,d in res],
                             batch_ms=batch,match=[d==baseline for m,d in res])
                    report['runs'].append(row)
                if rep%5==4 or rep==-1:
                    print(sec,n,rep,row['ms'],row['match'],flush=True)
                    (dest/'raw.json').write_text(json.dumps(report,indent=2))
        del frames
for c in converters:
    c.shutdown()

