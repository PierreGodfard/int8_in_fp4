"""Isolated weighted model profiles. Run from a CUDA 13 image, never in an HTTP run."""
import argparse
import ctypes as C
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fixtures541 as F
from fixtures541 import require

ARMS={'fp4':'5c2a2d20a34ea73b3493e13c874912ccf0d00e9ccdf019a92a97bda1510ae627',
      'pilot-537':'08a312df71c2183172f7f5deee494e8ed55c749c94fac1f7cdec40093d3f1179'}
PIN={'include/cupti.h':'2b0a3268524bf80c13ffb173b7271295ee81161d220ea28951d748d5af26bd0e',
     'include/cupti_activity.h':'914cd60f2d76af0d9d3c8d680d14099922aedaebcd8156111c6a070bda6b3fff',
     'lib/libcupti.so.13':'e2f9ed861fe27c492b8bb52b5e3220ef5120f3edcda36312e96b7fd8a186be3e'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path,record):
    path.write_text(json.dumps(record,sort_keys=True,allow_nan=False,indent=2)+'\n')


class Collector:
    def __init__(self,out):
        self.out=out
        self.ready=False
        for cu in (Path(sysconfig.get_paths()['purelib'])/'nvidia/cu13',
                   Path('/usr/local/lib/python3.12/dist-packages/nvidia/cu13')):
            if all((cu/n).is_file() and sha(cu/n)==h for n,h in PIN.items()):
                break
        else:
            raise RuntimeError('No matching CUDA 13 CUPTI ABI')
        self.preload=C.CDLL(str(cu/'lib/libcupti.so.13'),mode=C.RTLD_GLOBAL)
        with tempfile.TemporaryDirectory() as tmp:
            lib=Path(tmp)/'activity541.so'
            for use_memory in (True,False):
                cmd=['g++','-std=c++17','-O2','-fPIC','-shared',HERE/'activity541.cpp','-o',lib,
                     '-I'+str(cu/'include'),'-I/usr/local/cuda/include','-Wl,-rpath,'+str(cu/'lib'),
                     cu/'lib/libcupti.so.13']
                if not use_memory: cmd+=['-DNO_MEM541']
                if subprocess.run(cmd,timeout=25).returncode==0: break
            else:
                raise RuntimeError('CUPTI compilation failed')
            self.lib=C.CDLL(str(lib))
        self.lib.begin541.argtypes=[]
        self.lib.end541.argtypes=[C.c_char_p,C.c_char_p]
        self.memory=use_memory

    def begin(self):
        status=self.lib.begin541()
        if status: raise RuntimeError('CUPTI unavailable at start, status '+str(status))

    def end(self):
        status=self.lib.end541(os.fsencode(self.out/'symbols.tsv'),os.fsencode(self.out/'spans.bin'))
        if status: raise RuntimeError('CUPTI collector rejected trace, status '+str(status))

    def archive(self):
        source=self.out/'spans.bin'
        with source.open('rb') as src, gzip.open(str(source)+'.gz','xb',compresslevel=1) as dst:
            shutil.copyfileobj(src,dst)
        source.unlink()
        return dict(cupti_pins=PIN,collection='cupti',memory=self.memory,
                    symbols_sha=sha(self.out/'symbols.tsv'),spans_sha=sha(self.out/'spans.bin.gz'))


def validate(a):
    require(sha(HERE/'expected.json')=='7e8ab965d2c8231bc80d1cf2673c4d335ddef1f37f4041dc98615e853a887d39','receipts pin')
    require(sha(HERE/'hashes541.json')=='b31f510c87e27a5d5cae664c262fbeaaba7aae0099b169cbc8cccd9a8318da07','KV pin')
    manifest=a.tree/'variant517.json'
    source=sha(manifest)
    require(source==ARMS.get(a.tree.name),'source manifest')
    for name,digest in json.loads(manifest.read_bytes())['files'].items():
        require(sha(a.tree/name)==digest,'arm '+name)
    plans=Path(os.environ['PLANS517'])
    digest=sha(plans/'plans.json')
    require(digest==(plans/'finished').read_text().strip(),'completed plans')
    return source,digest


def cache_hash(e):
    # Only initialized bytes. Match the layer order of the previous 537 pilot.
    hashes=[]
    for rec,k0,v0 in e.cache:
        h=hashlib.sha256()
        for x in (rec[:,:e.p+e.o-2],k0,v0):
            h.update(x.cpu().contiguous().numpy())
        hashes.append(h.hexdigest())
    require(len(hashes)==32,'layer count')
    return F.digest(hashes)


class Markers:
    """Fallback on systems without activity tracing. Timing events perturb replay."""
    def __init__(self,torch,e,task):
        self.torch=torch
        self.task=task
        self.marks=[]
        self.windows=[]
        self.positions=[]
        self.e=e
        if task=='P3':
            # Captured only. The instrumented graph is replayed at 12 evenly spaced positions.
            self.positions=[1+(2*i+1)*(e.o-1)//24 for i in range(12)]
            self.graph=torch.cuda.CUDAGraph()
            e.model.trace=self.mark
            try:
                with torch.cuda.graph(self.graph,stream=e.stream):
                    e.decode()
            finally:
                e.model.trace=None

    def mark(self,name):
        kw=dict(enable_timing=True)
        if self.task=='P3':kw['external']=True
        event=self.torch.cuda.Event(**kw)
        event.record()
        self.marks.append((name,event))

    def read(self,start,end,index):
        end.synchronize()
        marks=[('other',start),*self.marks,('end',end)]
        rows=[[label,t.elapsed_time(next_t)*.001] for (label,t),(_,next_t) in zip(marks,marks[1:])]
        self.windows.append(dict(step=index,spans=rows,event_s=start.elapsed_time(end)*.001))

    def probe(self,i,out):
        a,b=[self.torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        self.graph.replay()
        out.copy_(self.e.tok)
        b.record()
        self.read(a,b,i)


def replay(e,inp,seeds,task,collector):
    # Mirror the warmed Engine.generate body exactly, inserting timing boundaries
    # and isolating one phase of a complete request. No HTTP or prompt H2D here.
    import torch
    import numpy as np
    pre=task=='P2'
    torch.cuda.synchronize()
    markers=None
    if not collector: markers=Markers(torch,e,task)
    with torch.cuda.stream(e.stream):
        e.shape(len(inp),seeds is not None)
        ids=torch.as_tensor(inp,device='cuda',dtype=torch.int64)
        out=torch.empty((e.o,e.c),dtype=torch.int32,device='cuda')
        start,mid,stop=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
        e.stream.synchronize()
        if pre:
            if collector:collector.begin()
            else:e.model.trace=markers.mark
        start.record()
        if seeds is not None:
            e.seeds.copy_(torch.from_numpy(np.asarray(seeds,dtype='<u8').view('<i8')))
        e.pos.fill_(e.p)
        e.prefill(ids)
        out[0].copy_(e.tok)
        e.pos.fill_(e.p)
        if pre:
            mid.record()
            mid.synchronize()
            if collector:collector.end()
            else:
                e.model.trace=None
                markers.read(start,mid,0)
        else:
            e.stream.synchronize()
            if collector:collector.begin()
            mid.record()
        for i in range(1,e.o):
            if not pre and markers and i in markers.positions:
                markers.probe(i,out[i])
                continue
            e.graph[e.p+i-1<e.model.short_limit].replay()
            out[i].copy_(e.tok)
        stop.record()
        stop.synchronize()
        if not pre and collector:collector.end()
        y=out.T.contiguous().cpu().numpy()
        e.read_audit()
        event_s=(start.elapsed_time(mid) if pre else mid.elapsed_time(stop))*.001
    return y,event_s,markers


def trial(e,a,rep,kind,collector=None):
    import torch
    import numpy as np
    _,prompts,seeds=F.fixture(a.task,rep)
    inp=np.asarray(prompts,dtype='<i4')
    old=dict(e.audit)
    g=e.graph
    print(a.task,kind,'starting',flush=True)
    torch.cuda.synchronize()
    t=time.perf_counter()
    if kind=='trace':
        y,seconds,markers=replay(e,inp,seeds,a.task,collector)
        result=dict(event_s=seconds)
    else:
        y=e.generate(inp,seeds)
        result=dict(e.phases)
    torch.cuda.synchronize()
    result['host_s']=time.perf_counter()-t
    require(e.graph and (g is e.graph)==(kind!='warm'),'graph reuse')
    ys=np.asarray(y,dtype='<i4')
    delta={k:v-old[k] for k,v in e.audit.items()}
    receipt=F.check(a.task,rep,prompts,seeds,ys,delta)
    proof=dict(input=hashlib.sha256(inp.tobytes()).hexdigest(),output=hashlib.sha256(ys.tobytes()).hexdigest(),
               receipt=receipt,seeds=F.digest(seeds),cache_digest=cache_hash(e))
    expected=json.loads((HERE/'hashes541.json').read_bytes())[a.task+str(rep)]
    require(proof==expected,'input, output, receipt, seed and initialized KV cache '+kind)
    result.update(proof,clips=delta)
    print(a.task,kind,'receipt, counters and cache verified',result.get('event_s') or (result['prefill_s'],result['decode_s']),flush=True)
    if kind=='trace':
        if collector:
            result.update(collector.archive())
        else:
            dump(a.output/'events.json',markers.windows)
            result.update(collection='events',events_sha=sha(a.output/'events.json'))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ('tree','bench','stream','output'):
        ap.add_argument('--'+arg,required=True,type=lambda x:Path(x).resolve())
    ap.add_argument('--task',required=True,choices=['P2','P3'])
    ap.add_argument('--events',action='store_true',help='force perturbative CUDA event fallback')
    a=ap.parse_args()
    start=time.time()
    a.output.mkdir(exist_ok=True,parents=True)
    require(not any((a.output/x).exists() for x in ('record.json','symbols.tsv','events.json','spans.bin.gz')),'unused output directory')
    source,plans=validate(a)
    collector=None
    if not a.events:
        try:collector=Collector(a.output)
        except (OSError,subprocess.SubprocessError,RuntimeError) as exc:
            print('CUDA event fallback:',repr(exc),flush=True)
    import torch
    require(torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(10,3),'one B300')
    torch.set_grad_enabled(False)
    F.BENCH=a.bench
    F.STREAM=a.stream
    F.fixture(a.task,1)
    sys.path.insert(0,str(a.tree))
    import engine
    require(Path(engine.__file__).resolve()==a.tree/'engine.py','engine path')
    p,o,_=F.TASKS[a.task]
    with torch.inference_mode():
        e=engine.Engine(p,o,json.loads((a.tree/'config.json').read_bytes()))
        require(e.stats['manifest_digest']==F.MANIFEST and e.stats['kernel_digest']==F.KERNEL and
                e.model.bits==6 and len(e.model.layers)==32 and len(e.model.head)==128256,'model identity')
        record=dict(task=a.task,batch=F.B,p=p,o=o,trial=F.TRIAL,rep=1,arm=a.tree.name,source=source,
                    plans=plans,gpu=str(torch.cuda.get_device_properties(0).uuid),torch=str(torch.__version__),
                    engine=e.stats,start=start)
        record['warm']=trial(e,a,0,'warm')
        record['clean']=trial(e,a,1,'clean')
        dump(a.output/'checks.json',record)
        try:
            record['trace']=trial(e,a,1,'trace',collector)
        except RuntimeError as exc:
            if not collector or not str(exc).startswith('CUPTI'):raise
            print('CUPTI failed. Retrying via external events in a clean process.',exc,flush=True)
            os.execv(sys.executable,[sys.executable,'-IBu',*sys.argv,'--events'])
    record['finish']=time.time()
    dump(a.output/'record.json',record)
    print(a.task,'profile recorded after',round(record['finish']-start,2),'s',flush=True)
    import analysis541
    analysis541.report(a.output)


if __name__=='__main__':
    main()
