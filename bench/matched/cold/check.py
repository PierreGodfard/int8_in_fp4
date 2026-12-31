"""Replay C16384 evidence from per-process logs, digests and request observations."""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import re,math,json
from statistics import mean

TARGET='C16384'
DRIVER_HASH='f1a33ad2fb69b65c8a36348e446de999396beef68b18797c9d0657f9f6451855'
VARIANTS={
    'native':'2efaaceede833776e24433b8c2f28d7dd6fa66a99d1fa4988139a38d42bfebbb',
    'fp4':'5c2a2d20a34ea73b3493e13c874912ccf0d00e9ccdf019a92a97bda1510ae627',
    'pilot-537':'08a312df71c2183172f7f5deee494e8ed55c749c94fac1f7cdec40093d3f1179',
}
BATCHES=(1,8)
FP4=('fp4','pilot-537')
STOCK=('standard','compact','wide')
PARAMETERS={'standard':(32768,1024,.95),'compact':(32768,64,.85),'wide':(65536,64,.85)}
MANIFEST='2d54cffb707d13960b41391b4e720f222d525ec98be8236839765f03ae0f8145'
STREAM='1b912bb2783903d18f69407294dc3e6aafbffa9b99553c7285c6dfc05a869f17'
LENGTH=16384
def check(ok,msg):
    if not ok:raise ValueError(msg)

def read(p):return json.loads(p.read_bytes())

def emit(p,obj):
    t=p.with_name(p.name+'.pending')
    t.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')
    t.replace(p)

def digest(p):return sha256(p.read_bytes()).hexdigest()

def sha(x):return type(x)==str and bool(re.fullmatch('[0-9a-f]{64}',x))


# PG19 frozen stream.json book_lengths[::5], in book order.
DEV=(57157,55746,122895,13819,40538,37492,117735,86528,36600,90281,
     83923,206231,58664,83376,36309,84103,329956,40885,205743,55847)

def assignments():
    # Independently reconstruct the pre-registered draws from nonoverlapping
    # windows. The first nine prompts are reserved and never benchmarked.
    pool={(book*5,64*k) for book,n in enumerate(DEV)
          for k in range((n+1)//LENGTH)}
    schedule={}
    for stage in ('tune','screen','confirm'):
        for b in BATCHES:
            for i in range(1 if stage=='tune' else 4):
                def key(w):
                    return sha256(f'dev-c16384-v1|C16384|{stage}|{b}|{i}|{w[0]}|{w[1]}'.encode()).digest()
                chosen=sorted(pool,key=key)[:b]
                pool.difference_update(chosen)
                schedule[stage,b,i]=list(map(list,chosen))
    return schedule

def screen():
    yield 'tune','standard',BATCHES
    yield 'screen','standard',BATCHES
    for a in ('native',*FP4):yield 'screen',a,BATCHES
    for a in STOCK[1:]:
        yield 'tune',a,BATCHES
        yield 'screen',a,BATCHES

def confirmation(choice):
    yield 'confirm','native',BATCHES  # independent witnesses
    schedule={}
    for a in (*STOCK,*FP4):
        b=tuple(b for b in BATCHES if a in (choice[str(b)]['fp4'],*choice[str(b)]['vllm']))
        if b:schedule[a]=b
    for turn,order in [(1,schedule),(2,reversed(schedule))]:
        for a in order:yield 'confirm'+str(turn),a,schedule[a]

def tuning(d,meta,name,stage,logname='log.txt'):
    log=(d/logname).read_text(errors='replace')
    log=re.sub(r'\x1b\[[0-9;]*m','',log)
    hits=re.findall(r'(Loaded|Saved) (\d+) configs (?:to|from) (.+?\.json)(?=\s|$)',log)
    check(len(hits)==1,(d,'missing or ambiguous FlashInfer tuning evidence',hits))
    kind,c,path=hits[0]
    saved=stage!='tune'
    check(kind==('Loaded' if saved else 'Saved') and int(c)>0,(d,'tactic mismatch'))
    rel=str(Path(path).relative_to(meta['cache']))
    check(rel in meta['after'] and sha(meta['after'][rel]),(d,'unknown tactics file'))
    before,after=meta['before'],meta['after']
    if saved:
        check(before==after,(d,'modified cache on warm restart'))
    else:
        check(rel not in before and after=={**before,rel:after[rel]},(d,'modified existing tuning key'))
    if saved:
        check('No tuned config covers fp8_gemm' not in log,(d,'missing tuned FP8 plan'))
    for token in ('Initializing a V1 LLM engine (v0.32.0)','quantization=modelopt,','max_seq_len=16384,',
                  'enable_prefix_caching=False','CUDAGraphMode.FULL_DECODE_ONLY',
                  'Selected FlashInferFP8ScaledMMLinearKernel',
                  'FlashInfer resolved query dtypes: prefill=torch.bfloat16, decode=torch.bfloat16, '
                  'decode_backend=trtllm-gen, kv_cache_dtype=torch.float8_e4m3fn, arch=sm103'):
        check(token in log,(d,'missing engine confirmation',token))
    if logname=='server.log':
        budget,cap,fraction=PARAMETERS[name]
        for token in (f"'max_num_seqs': {cap},",f"'gpu_memory_utilization': {fraction},",
                      f"'max_cudagraph_capture_size': {cap},",'enable_chunked_prefill=True',
                      f'Chunked prefill is enabled with max_num_batched_tokens={budget}.'):
            check(token in log,(d,'source log configuration',token))
    return dict(file=rel,count=int(c),hash=meta['after'][rel])

# Pinned HTTP harness used to produce the tuning files on the replacement device.
HTTP_HASHES={
    'campaign.py':'76d42c08801eeacc7a2633dd9d4d303fd49aebaed87845e302a55b968e3ad360',
    'run.py':'5512d65038a81a0d54f216d0a9381ecd76843fb2ebede05a4ed2be596d8db9ec',
    'groups.json':'2ee04ece15334ef6ef35c195e2c2d05525b84209f0ce9bf88817dff1270dff01',
    'stock_files.json':'9aff6e52ed802b509b9e37c322c3a4b6b8822dbd81b8e297288441a383bfa47c',
    'client.py':'8f75aefd39e3e5c8b8dc0aae36dcd01c40e18e913210e004016aa64540b2bba0',
    'check_controls.py':'77a300783d21a9c7749d2234a5204109055a8bb5f994518c5a91c2149b75d5fc',
}
HTTP_ENV={'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','OPENBLAS_NUM_THREADS':'4',
          'OMP_NUM_THREADS':'4','VLLM_NO_USAGE_STATS':'1','DO_NOT_TRACK':'1'}

def stock_command(model,arm):
    budget,cap,fraction=PARAMETERS[arm]
    return ['vllm','serve',model,'--served-model-name','m','--host','127.0.0.1','--port','8302',
            '--performance-mode','throughput','--no-enable-prefix-caching',
            '--gpu-memory-utilization',str(fraction),'--max-num-seqs',str(cap),
            '--max-num-batched-tokens',str(budget),'--kv-cache-dtype','fp8_e4m3',
            '--quantization','modelopt','--attention-backend','FLASHINFER',
            '--attention-config',json.dumps({'disable_flashinfer_q_quantization':True}),
            '--max-model-len','16384','--compilation-config',
            json.dumps(dict(cudagraph_mode='FULL_DECODE_ONLY',max_cudagraph_capture_size=cap))]

def cache_state(directory):
    return {str(f.relative_to(directory)):digest(f) for f in sorted(directory.rglob('*.json'))}

def validate_blob(root,evidence):
    key=evidence['file']
    check(re.fullmatch(r'[0-9a-f]{64}/autotune_configs(?:_dp0_rank0)?\.json',key),
          (root,'noncanonical fingerprint'))
    f=root/key
    check(not f.is_symlink() and not f.parent.is_symlink() and digest(f)==evidence['hash'],
          (f,'configuration integrity'))
    payload=read(f)
    check('B300' in payload['_metadata']['gpu'] and
          sum(k.startswith('(') for k in payload)==evidence['count'] and
          any(k.startswith("('fp8_gemm'") for k in payload),(f,'configuration count or GPU'))

def p2_source(http,arm):
    """Verify original tune, first warm P2 restart, harness, device and immutable file."""
    meta=read(http/'campaign.json')
    check(all(meta['sources'].get(k)==v for k,v in HTTP_HASHES.items()),'unexpected P2 harness')
    paths=meta['paths']
    gpu=meta['device'].split(',')[0]
    check('B300' in meta['device'] and gpu.startswith('GPU-'),'unexpected P2 device')
    remote=str(Path(paths['output'])/'P2'/'cache'/arm)
    ids={'campaign.json':digest(http/'campaign.json')}
    order=[(b,k,i) for b in (8,32) for k,i in [('warm',0),('timed',0),('timed',1),('timed',2)]]
    end=meta['created']
    for stage in ('tune','screen'):
        d=http/'P2'/(stage+'-'+arm)/'P2'
        m=read(d/'launch.json')
        check(m['server']==stock_command(paths['model'],arm) and m['settings']==HTTP_ENV,
              (d,'P2 configuration'))
        check(m['flashinfer_cache']==remote and m['gpu']==meta['device'] and
              end<=m['start']<m['ready']<=m['finish'],(d,'P2 provenance'))
        end=m['finish']
        e=tuning(d,dict(m,cache=remote),arm,stage,logname='server.log')
        check(m['after']=={e['file']:e['hash']},(d,'ambiguous tuning directory'))
        files=['launch.json','server.log']
        if stage=='tune':
            check(not m['clients'] and not (d/'panel.jsonl').exists(),(d,'unexpected tune requests'))
            source=e
        else:
            check(e==source and len(m['clients'])==1,(d,'different P2 restart'))
            panel=[json.loads(x) for x in (d/'panel.jsonl').read_bytes().splitlines()]
            check([(r['c'],r['kind'],r['rep']) for r in panel]==order,(d,'wrong P2 draws'))
            for r in panel:
                check(r['campaign_run']==meta['campaign'] and r['gpu_uuid']==gpu and
                      r['sources_sha256']==HTTP_HASHES['client.py'] and r['ok'] and
                      r['trial']=='dev-498-v1' and r['corpus_sha256']==STREAM and
                      (r['shape'],r['side'],r['p'],r['o'],r['mode'])==('P2','stock',15872,512,0)
                      and r['prefix_hit_tokens']==0,(d,'P2 restart binding'))
            files.append('panel.jsonl')
        for f in files:ids[str((d/f).relative_to(http))]=digest(d/f)
    directory=http/'P2'/'cache'/arm
    validate_blob(directory,source)
    check(cache_state(directory)==m['after'],(directory,'source cache changed'))
    return dict(arm=arm,gpu=gpu,device=meta['device'],campaign=meta['campaign'],cache=remote,
                model=paths['model'],stream=paths['stream'],release=paths['release'],
                fingerprint=source,finished=end,proof=ids)

def guard_for(cache,logpath,active,allow):
    evidence,_,before=active
    return dict(cache=str(cache),log=str(logpath),before=before,expected=evidence,allow_new=allow)


def choose(values):
    """Screen by per-configuration mean. Preserve all three draws."""
    choice={}
    for b in BATCHES:
        def val(a):
            xs=values['screen',a,b]
            check(len(xs)==3,(a,b,'missing screening measurements'))
            return mean(xs)
        choice[str(b)]=dict(fp4=min(FP4,key=val),vllm=sorted(STOCK,key=val)[:2])
    return choice

def totals(values,selection):
    report={}
    for b in BATCHES:
        chosen=selection[str(b)]
        def timed(a):
            xs=values['confirm1',a,b]+values['confirm2',a,b]
            check(len(xs)==6,(b,a,'missing confirmation draws'))
            return xs
        f=chosen['fp4']
        v=min(chosen['vllm'],key=lambda a:mean(timed(a)))
        fv,vv=timed(f),timed(v)
        xf,xv=mean(fv),mean(vv)
        report[str(b)]=dict(task=TARGET,batch=b,input_tokens=LENGTH*b,output_tokens=0,fp4=f,vllm=v,
            fp4_s=xf,vllm_s=xv,fp4_x=xf/xv,fp4_tokens_s=LENGTH*b/xf,vllm_tokens_s=LENGTH*b/xv,
            fp4_calls_s=fv,vllm_calls_s=vv,by_order_x=[mean(fv[k:k+3])/mean(vv[k:k+3]) for k in (0,3)],
            all_finalists_s={a:mean(timed(a)) for a in chosen['vllm']})
    return report

class Audit:
    def __init__(self):
        self.configs={}
        self.sources={}
        self.fallback=set()
        self.device=None
        self.shared={}
        self.windows={}
        self.assignment=assignments()
        self.values=defaultdict(list)
        self.calls=0
        self.end=0
        self.drivers=set()
    def attach(self,root,arm):
        source=p2_source(root.parent/'http',arm)
        check(read(root/('source-'+arm+'.json'))==source,(arm,'P2 source record changed'))
        if self.device is None:self.device=source['gpu']
        check(source['gpu']==self.device and arm not in self.sources,(arm,'device or source mismatch'))
        self.end=max(self.end,source['finished'])
        self.sources[arm]=source
        e=source['fingerprint']
        validate_blob(root/'cache'/arm,e)
        self.configs[arm]=(e,None,{e['file']:e['hash']})
        tune=root/('tune-'+arm)
        if tune.exists():self.observe(tune,'tune',arm,BATCHES)
    def observe(self,d,tag,arm,levels):
        stage='confirm' if tag.startswith('confirm') else tag
        stock=arm in STOCK
        meta=read(d/'launch.json')
        # An observed key miss is archived under tune-* using its original
        # startup arguments. It emitted an empty measurement file and exited.
        intended='screen' if tag=='tune' else tag
        check(meta['name']==intended+'-'+arm and meta['returncode']==0,(d,'wrong/incomplete launch'))
        cmd=meta['cmd']
        def option(name):return cmd[cmd.index('--'+name)+1]
        check(option('stage')==('screen' if stage=='tune' else stage) and option('arm')==('vllm' if stock else arm),(d,'wrong arm'))
        check((tag=='confirm2')==('--reverse' in cmd) and option('batches')==','.join(map(str,levels)),(d,'wrong order'))
        check(meta['driver']==DRIVER_HASH and meta['stream']==STREAM and sha(meta['measure_sha']),(d,'missing launch identities'))
        check(meta['end']>=meta['start']>=self.end,(d,'overlapping clocks'))
        self.end=meta['end']
        if not self.device:self.device=meta['gpu']
        check(meta['gpu']==self.device and self.device,(d,'different GPU'))
        check(meta['measure_sha']==digest(d/'measure.jsonl') and meta['log_sha']==digest(d/'log.txt'),(d,'changed on disk'))
        self.drivers.add(meta['driver'])
        if stock:
            check(option('setting')==arm and tuple(meta['parameters'])==PARAMETERS[arm],(d,'mislabelled setting'))
            source=self.sources[arm]
            check(source['model']==option('model') and source['stream']==option('stream') and
                  source['proof']['campaign.json']==meta['source_campaign_sha'],(d,'P2 model binding'))
            visit=Path(option('output')).parent
            cache=visit.parent/'cache'/arm
            active=self.configs[arm]
            check(visit.name==meta['name'] and str(cache)==meta['cache']!=source['cache'] and
                  active[1] in (None,meta['cache']) and active[2]==meta['before'],(d,'cache binding'))
            allow=intended=='screen' and arm not in self.fallback
            check(meta['guard']==guard_for(cache,visit/'log.txt',active,allow),(d,'wrong startup guard'))
            evidence=tuning(d,meta,arm,stage)
            validate_blob(d.parent/'cache'/arm,evidence)
            if stage=='tune':
                check(allow and 'C16384_COLD_STARTUP_ONLY' in (d/'log.txt').read_text(errors='replace')
                      and (d/'measure.jsonl').stat().st_size==0,(d,'unexpected tuning run'))
                self.fallback.add(arm)
            else:
                check(active[0]==evidence and active[2]==meta['after'],(d,'tune/restart mismatch'))
            self.configs[arm]=(evidence,meta['cache'],meta['after'])
        order=[] if stage=='tune' else [(b,i) for b in levels[::(-1 if tag=='confirm2' else 1)] for i in range(4)]
        rows=[json.loads(r) for r in (d/'measure.jsonl').read_bytes().splitlines()]
        check(len(rows)==len(order),(d,'missing measurements'))
        prior=meta['start']
        for r,(b,i) in zip(rows,order,strict=True):
            expected=dict(task=TARGET,driver='cold-541-v1',arm='vllm' if stock else arm,
                          setting=arm if stock else None,batch=b,input_tokens=b*LENGTH,output_tokens=0,
                          stage=stage,draw=i,warm=(i==0),source=meta['driver'])
            check(all(r[k]==v for k,v in expected.items()),(d,'unexpected measurement metadata',i,b))
            check(r['gpu'].lower().removeprefix('gpu-')==self.device.lower().removeprefix('gpu-'),(d,'GPU binding'))
            wall=r['worker_s']
            check(0<r['event_s']<=wall+.002 and math.isfinite(wall) and wall>0,(d,'invalid clocks'))
            check(prior+wall<=r['end_utc']+.01 and r['end_utc']<=meta['end']+.01,(d,'timestamp mismatch'))
            prior=r['end_utc']
            check(sha(r['input_sha256']) and r['windows']==self.assignment[stage,b,i],(d,'missing input identity'))
            for j,(book,index) in enumerate(r['windows']):
                check(0<=book<100 and book%5==0 and index>=0 and index%64==0,(d,'non-development window'))
                where=(stage,b,i,j)
                check(self.windows.setdefault((book,index),where)==where,(d,'duplicate test window'))
            def bind(k,v):check(self.shared.setdefault(k,v)==v,(d,'mismatch',k))
            bind(('prompt',stage,b,i),(r['input_sha256'],r['windows']))
            if stock:
                chunk=PARAMETERS[arm][0]//LENGTH
                expected_rows=[min(chunk,b-j) for j in range(0,b,chunk)]
                check(r['steps']==len(expected_rows) and r['bypass_rows']==expected_rows,(d,'head bypass'))
                check(r['block_size']>0 and LENGTH%r['block_size']==0,(d,'bad KV block size'))
            else:
                check(r['enrollment']==MANIFEST and VARIANTS[arm]==meta['variant']==r['variant'],(d,'wrong model'))
                bind(('variant',arm),r['variant'])
                if arm!='native':
                    check(sha(r['plans']),(d,'missing plan identity'))
                    bind('plans',r['plans'])
                check(sha(r['last']) and len(r['kv'])==32 and all(map(sha,r['kv'])),(d,'missing exact witnesses'))
                check(len(r['clips'])==7 and all(type(x)==int and x>=0 for x in r['clips']) and not r['clips'][2],(d,'clipping audit'))
                for f in ('clips','last','kv'):
                    bind((f,stage,b,i),r[f])
            self.calls+=1
            if i:self.values[tag,arm,b].append(wall)

def verify(root):
    root=Path(root)
    a=Audit()
    for step in screen():
        if step[0]=='tune':a.attach(root,step[1])
        else:a.observe(root/(step[0]+'-'+step[1]),*step)
    choice=choose(a.values)
    check(read(root/'selection.json')==choice,'unverified finalists')
    for step in confirmation(choice):a.observe(root/(step[0]+'-'+step[1]),*step)
    check(len(a.windows)==72,'insufficient disjoint draw coverage')
    report=totals(a.values,choice)
    origins={}
    for spec,(active,_,after) in a.configs.items():
        check(cache_state(root/'cache'/spec)==after,('tuning files differ',spec))
        origins[spec]=dict(source='cold-restart' if spec in a.fallback else 'P2-restart',**active)
    return dict(results=report,calls=a.calls,unique_prompts=len(a.windows),
                driver_hashes=sorted(a.drivers),tuning=origins)

if __name__=='__main__':
    import sys
    root=Path(sys.argv[1])
    result=verify(root)
    if (root/'report.json').exists():check(result==read(root/'report.json'),'summary mismatch')
    print(json.dumps(result,sort_keys=True,indent=2))
