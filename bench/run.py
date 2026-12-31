"""Launch and time one calibrated HTTP group or the full panel on an idle GPU."""
import argparse
from hashlib import sha256, sha1, file_digest
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess as sp
import sys
import time
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent
GROUPS = json.loads((HERE/'groups.json').read_text())
TASKS = {c[0]: g for g in GROUPS for c in g['clients']}
PORT = '8302'
URL = 'http://127.0.0.1:' + PORT

def verify_inputs(args):
    if not args.stream.is_file() or json.loads(args.stream.with_suffix('.json').read_text())['sha256']!='1b912bb2783903d18f69407294dc3e6aafbffa9b99553c7285c6dfc05a869f17':
        raise ValueError('Expected frozen stream.npy and stream.json. The client will also hash the array.')
    if args.side=='stock':
        # Use the upstream blob ID convention for small Git files and the
        # LFS object digest for the two large safetensors files.
        for name,expected in json.loads((HERE/'stock_files.json').read_text()).items():
            p=args.model/name
            if len(expected)==64:
                with p.open('rb') as f:
                    actual=file_digest(f,'sha256').hexdigest()
            else:
                actual=sha1(b'blob %d\0'%p.stat().st_size+p.read_bytes()).hexdigest()
            if actual!=expected:
                raise ValueError(f'Unexpected model asset {name}')
        return
    meta=json.loads((args.tree/'variant517.json').read_text())
    if not os.getenv('ST_MODEL_DIR'):
        raise ValueError('ST_MODEL_DIR must name the pinned enrollment')
    if meta['linear']!='native' and not os.getenv('PLANS517'):
        raise ValueError('PLANS517 must name completed plans for this device')
    if not (args.tree/'liblaw_a.so').is_file():
        raise ValueError('Prepare the engine with scripts/prepare.py first')

def configure(g, args):
    flags = g['flags']
    first = g['clients'][0][0]
    cmd = ['vllm','serve',str(args.model),*flags]
    env = dict(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OPENBLAS_NUM_THREADS='4',
               OMP_NUM_THREADS='4', VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1')
    if args.side == 'candidate':
        from client import FIXED
        length = int(flags[flags.index('--max-model-len')+1])
        p,o = (15900,250) if first=='P4' else FIXED[first][:2]
        assert length==p+o
        slots = max(map(int,g['clients'][0][4:]))
        env.update(SHAPE302=f'{p},{o}',CAP302='1536',SLOTS302=str(slots),
                   CONTEXT302=str(length),AUTO_PREFIX302='0',PORT302=PORT,
                   CLOSED501='1',PREFILL501='bounded')
        cmd = [sys.executable,'-u']
        cmd += [str(args.tree/'cached.py')] if first=='P4' else [str(args.tree/'fixed.py'),PORT,'W1']
    clients = []
    for item in g['clients']:
        argv = item.copy()
        argv[2] = args.side
        clients.append([sys.executable,'-IBu',str(HERE/'client.py'),args.side,*argv,
                        '--stream',str(args.stream),'--harness',str(HERE),'--url',URL])
    return cmd,env,clients

def gpu(query):
    return sp.check_output(['nvidia-smi','--query-'+query,'--format=csv,noheader'], text=True).strip()

def cache_hashes(cache):
    if not cache:
        return {}
    root=Path(cache)
    return {str(p.relative_to(root)):sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*.json')) if p.is_file()}

def run(g,args,run_id):
    name = g['clients'][0][0]
    cmd,settings,clients = configure(g,args)
    for v in [cmd,*clients]:
        print(shlex.join(v),flush=True)
    if args.dry_run:
        return
    if gpu('compute-apps=pid'):
        raise RuntimeError('Need one idle GPU')
    d = args.output / name
    d.mkdir(parents=True)
    env = dict(os.environ,**settings,REC=str(d))
    if args.side=='stock':
        # Explicit path lets users control fresh and restarted FlashInfer visits.
        if args.cache is not None:
            args.cache.mkdir(exist_ok=True,parents=True)
            env['VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR'] = str(args.cache)
    cache = env.get('VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR') if args.side=='stock' else None
    meta = dict(server=cmd,clients=clients,settings=settings,before=cache_hashes(cache),
                flashinfer_cache=env.get('VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR','image default'),
                start=time.time(),gpu=gpu('gpu=uuid,name,driver_version'))
    (d/'launch.json').write_text(json.dumps(meta,indent=2))
    with (d/'server.log').open('wb') as log:
        proc=sp.Popen(cmd,env=env,stdout=log,stderr=sp.STDOUT,start_new_session=True)
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f'Server exited. See {d}/server.log')
            if time.time() - meta['start'] > 1200:
                raise TimeoutError('Server startup timed out')
            try:
                with urllib.request.urlopen(URL+'/health',timeout=5) as r:
                    if r.status==200:
                        break
            except OSError:
                pass
            time.sleep(2)
        meta['ready']=time.time()
        env['BINDING504']=json.dumps(dict(campaign_run=run_id,visit_id=uuid.uuid4().hex,
            server_pid=proc.pid,gpu_uuid=gpu('gpu=uuid'),
            sources_sha256=sha256((HERE/'client.py').read_bytes()).hexdigest()))
        for client in clients:
            sp.run(client,env=env,check=True)
        meta['finish']=time.time()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(30)
            except sp.TimeoutExpired:
                pass
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        meta.update(after=cache_hashes(cache),exit_code=proc.returncode)
        (d/'launch.json').write_text(json.dumps(meta,indent=2))
        for _ in range(30):
            if not gpu('compute-apps=pid'):
                break
            time.sleep(1)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('side',choices=['stock','candidate'])
    ap.add_argument('group',choices=['all',*TASKS],help='P3 includes W4 and P1 includes W2')
    ap.add_argument('--stream',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True,help='New directory for this run')
    ap.add_argument('--model',type=Path,help='Local stock FP8 snapshot')
    ap.add_argument('--tree',type=Path,help='Prepared exact engine')
    ap.add_argument('--cache',type=Path,help='Optional persistent FlashInfer autotune directory')
    ap.add_argument('--dry-run',action='store_true')
    args=ap.parse_args()
    if args.side=='stock' and not args.model:
        ap.error('stock requires --model')
    if args.side=='candidate' and not args.tree:
        ap.error('candidate requires --tree')
    if not args.dry_run:
        verify_inputs(args)
        args.output.mkdir(parents=True)
    run_id=uuid.uuid4().hex
    for g in GROUPS if args.group=='all' else [TASKS[args.group]]:
        run(g,args,run_id)

if __name__=='__main__':
    sys.path.insert(0,str(HERE))
    main()
