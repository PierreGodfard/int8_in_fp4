"""Run or replay the matched B300 HTTP panel. Uses one already provisioned GPU.

All paths below the output directory persist across steps. Completed visits are
replayed on resume, never selectively rerun. An expired run can be resumed from
the first incomplete visit on the same GPU. P3 and P4 use P2 vLLM tuning,
so finish the P2 screen first. Only P4 enables prefix caching. The outer deadline
still must be enforced by the caller.
"""
from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import signal
import statistics
import sys
import time
from types import SimpleNamespace
import uuid

HERE = Path(__file__).resolve().parent
REF = HERE/'reference541.json'
REF_HASH = '0b25a4aea83b9eab78b2ba4edff751e92d737a5b6595eeb82c85b89c5986da99'
MANIFEST = '2d54cffb707d13960b41391b4e720f222d525ec98be8236839765f03ae0f8145'
KERNEL = 'f0ff87de2faad798a1f970e4514fc46e8a0c644d3c2cea52489fdd7661d81784'
STREAM = '1b912bb2783903d18f69407294dc3e6aafbffa9b99553c7285c6dfc05a869f17'
SETTINGS = {'standard': (32768,1024,'0.95'), 'compact': (32768,64,'0.85'),
            'wide': (65536,64,'0.85')}
FP4 = ('fp4','pilot-537')
EXACT = (*FP4,'native')
SHAPES = {'P2':(15872,512,0),'P3':(1000,4000,1),'P4':(15900,250,1)}
STOCK_CONTEXT=16384
CACHE_OWNER='P2'
BATCHES = (8,32)
DRAWS = (('warm',0),('timed',0),('timed',1),('timed',2))
TRIAL = {'screen':'dev-498-v1','confirm':'dev-541-confirm-v1'}
SITES = {s+'_clipped' for s in ('QKV','prefill_attention','decode_attention','O','gate_up','down','other')} | {'unresolved'}
STOCK_ID = ('input_sha256','windows','corpus_sha256','trial')
EXACT_ID = ('canonical_request_sha256','seed_sha256','receipts_sha256','counts')
REFERENCE = json.loads(REF.read_bytes())


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    pending=path.with_suffix(path.suffix+'.partial')
    pending.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
    pending.replace(path)


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def tuning_flags(task,cmd):
    # Only the shared tuning compatibility comparison ignores P4's prefix
    # flag. The raw launch, log and observed credits verify the real policy.
    flags=list(cmd)
    enabled='--enable-prefix-caching'
    disabled='--no-enable-prefix-caching'
    require(flags.count(enabled)==int(task=='P4') and flags.count(disabled)==int(task!='P4'),
            'unexpected prefix flags')
    if task=='P4':
        flags[flags.index(enabled)]=disabled
    return flags


def arm_group(task, arm, levels):
    g = deepcopy(run.TASKS[task])
    flags = g['flags']
    p,o,_=SHAPES[task]
    length=flags.index('--max-model-len')+1
    require(int(flags[length])==p+o,'wrong workload context')
    if arm in SETTINGS:
        # Only change the stock engine ceiling. The client and exact
        # engine keep the original task dimensions.
        flags[length]=str(STOCK_CONTEXT)
        require(tuning_flags(task,flags)==run.TASKS[CACHE_OWNER]['flags'],'different tuning flags')
        budget,cap,fraction=SETTINGS[arm]
        flags[flags.index('--gpu-memory-utilization')+1]=fraction
        flags[flags.index('--max-num-batched-tokens')+1]=str(budget)
        flags[flags.index('--max-num-seqs')+1]=str(cap)
        i=flags.index('--compilation-config')+1
        cfg=json.loads(flags[i])
        cfg['max_cudagraph_capture_size']=cap
        flags[i]=json.dumps(cfg)
    # Drop W4 from P3. The active client consumes all listed levels in order 8,32.
    g['clients']=[[task,'--label',arm,'--levels',*map(str,levels)]]
    require(('--enable-prefix-caching' in flags)==(task=='P4'), 'wrong prefix policy')
    return g


def configure(g, a):
    cmd,settings,clients=base_configure(g,a)
    if a.stage=='tune':
        # The first process autotunes at engine startup. It supplies no serving measurement.
        return cmd,settings,[]
    client,=clients
    client.extend(['--trial',TRIAL[a.stage]])
    if a.round==2 and a.levels==[32,8]:
        # Preserve 32 slots in the P4 server while reversing the load order.
        i=client.index('--levels')+1
        require(client[i:i+2]==['32','8'],'unexpected load arguments')
        clients=[client[:i]+[str(b)]+client[i+2:] for b in a.levels]
    return cmd,settings,clients


def load_harness(release):
    global run,base_configure,tuning_record
    sys.path.insert(0,str(release/'bench'))
    import run
    from check_controls import tuning_record
    require(run.HERE==(release/'bench').resolve(),'unexpected harness')
    base_configure=run.configure
    run.configure=configure


def check_stock_log(text,task,arm):
    budget,cap,fraction=SETTINGS[arm]
    for token in ['Initializing a V1 LLM engine (v0.32.0)','quantization=modelopt,',
                 'max_seq_len=%d,'%STOCK_CONTEXT,"'max_num_seqs': %d,"%cap,
                 "'gpu_memory_utilization': %s,"%fraction,
                 'FlashInfer resolved query dtypes: prefill=torch.bfloat16, decode=torch.bfloat16, '
                 'decode_backend=trtllm-gen, kv_cache_dtype=torch.float8_e4m3fn, arch=sm103',
                 'Selected FlashInferFP8ScaledMMLinearKernel',
                 'enable_prefix_caching='+str(task=='P4'),'enable_chunked_prefill=True',
                 'Chunked prefill is enabled with max_num_batched_tokens=%d.'%budget,
                 'CUDAGraphMode.FULL_DECODE_ONLY',"'max_cudagraph_capture_size': %d,"%cap]:
        require(token in text, 'missing vLLM engine setting '+token)
    sizes=re.findall(r"'cudagraph_capture_sizes': (\[[0-9, ]+\])",text)
    require(len(sizes)==1 and {1,8,32,cap}<=set(json.loads(sizes[0])), 'wrong capture sizes')


def schedule_screen(task):
    # Rotate screen order by task. Trials use the same prompts and one calibration.
    idx=list(SHAPES).index(task)
    settings=list(SETTINGS)
    settings=settings[idx:]+settings[:idx]
    for a in FP4[::(1 if idx%2==0 else -1)]:
        yield 'screen',0,a,list(BATCHES)
    for a in settings:
        if CACHE_OWNER==task:
            yield 'tune',0,a,list(BATCHES)
        yield 'screen',0,a,list(BATCHES)


def schedule_confirm(selection):
    # A finalist may be selected at only one load. Coalesce shared launches.
    route=defaultdict(list)
    for b in BATCHES:
        s=selection[str(b)]
        for arm in (s['fp4'],*s['vllm']):
            route[arm].append(b)
    order=[a for a in [*FP4,*SETTINGS] if a in route]
    for turn,direction in [(1,1),(2,-1)]:
        for a in order[::direction]:
            yield 'confirm',turn,a,route[a][::direction]


def visit_name(stage, turn, arm):
    return ('confirm%d'%turn if stage=='confirm' else stage)+'-'+arm


def read_panel(d):
    return [json.loads(line) for line in (d/'panel.jsonl').read_text().splitlines()]


def normalize(rows, task, levels, stock, stage):
    order=[(b,k,i) for b in levels for k,i in DRAWS]
    require([(r['c'],r['kind'],r['rep']) for r in rows]==order, 'incomplete, duplicate or out-of-order request')
    p,o,mode=SHAPES[task]
    audit={s:0 for s in SITES}
    out=[]
    closed=0
    hits=0
    for r in rows:
        b=r['c']
        ident=(task,b,r['kind'],r['rep'])
        require(r['ok'] and r['trial']==TRIAL[stage] and r['corpus_sha256']==STREAM, 'trial or corpus mismatch')
        require((r['shape'],r['p'],r['o'],r['mode'])==(task,p,o,mode),'unexpected task dimensions')
        require(r['usage']['prompt_tokens']==p*b and r['usage']['completion_tokens']==o*b,'unexpected usage')
        require(math.isfinite(r['s']) and r['s']>0,'invalid HTTP time')
        if stock:
            require(r['side']=='stock' and r['input_sha256']==r['canonical_request_sha256'],'stock request')
            for suffix in ('num_preemptions_total','request_num_preemptions_sum','external_prefix_cache_hits_total',
                           'prefix_cache_hits_total'):
                values=[float(x.split()[-1]) for x in r['stock_metrics'] if x.split('{')[0]=='vllm:'+suffix]
                if suffix=='prefix_cache_hits_total' and task=='P4':
                    require(len(values)==1 and math.isfinite(values[0]) and values[0]>=b*14992,'P4 prefix credit')
                else:
                    require(values==[0.0],'missing or nonzero '+suffix)
        else:
            device=r['engine_identity']
            require(device['manifest_digest']==MANIFEST and device['kernel_digest']==KERNEL and
                    device['key_bits']==6 and 'B300' in device['gpu'],'wrong enrollment')
            require(r['side']=='candidate' and r['audit']==0 and r['counts']['unresolved']==0,'exact audit')
            require(set(r['counts'])==SITES and all(type(v)==int and v>=audit[k] for k,v in r['counts'].items()),
                    'invalid cumulative counters')
            if r['kind']=='warm':
                # Subtract the previous batch size endpoint. This retains priming
                # work in the first P4 snapshot for every load.
                base=audit
            audit=r['counts']
            r=dict(r,counts={k:v-base[k] for k,v in audit.items()})
            require(re.fullmatch(r'[0-9a-f]{64}',r['receipts_sha256']), 'bad receipt')
            ph=r['phases']
            require(ph['clock']=='event' and not ph.get('ticks',0) and
                    0<ph['prefill_s']<r['server_s']<=r['s'] and 0<ph['decode_s'] and
                    ph['prefill_s']+ph['decode_s']<=r['server_s']+.002,'invalid nested clock')
            if task=='P4':
                closed+=1
                hits+=b
                require((r['closed'],r['queries'],r['hits'])==(closed,hits,hits),'P4 counters')
        if task=='P4':
            require(r['hit_tokens']==b*(14992 if stock else 15000),'wrong prefix hit count')
        else:
            require(r['prefix_hit_tokens']==0,'unexpected reuse')
        key=f"{task}/{mode}/{b}/{r['kind']}/{r['rep']}"
        ref=REFERENCE[key]
        if stage=='screen':
            for k,v in ref.items():
                if stock and k in EXACT_ID:
                    continue
                require(r[k]==v,f'{ident} historical {k} mismatch')
        else:
            require(r['windows']!=ref['windows'] and r['input_sha256']!=ref['input_sha256'],
                    'repeated development draw')
        out.append(r)
    return out


def ranking(samples,stage):
    cells=defaultdict(list)
    for x in samples:
        if x['stage']==stage and x['arm']!='native':
            cells[x['batch'],x['arm']].extend(x['timed_s'])
    return {str(b):{a:statistics.mean(v) for (batch,a),v in cells.items() if b==batch}
            for b in BATCHES}


def selection(samples):
    means=ranking(samples,'screen')
    choices={}
    for b,db in means.items():
        require(set(db)==set(FP4)|set(SETTINGS),'incomplete screen')
        choices[b]={'fp4':min(FP4,key=db.get),'vllm':sorted(SETTINGS,key=db.get)[:2],
                    'screen_mean_s':db}
    return choices


def results(samples,choices,verified):
    means=ranking(samples,'confirm')
    output={}
    for b,db in means.items():
        choice=choices[b]
        require(set(db)=={choice['fp4'],*choice['vllm']},'missing finalist')
        for arm in db:
            lines=[x for x in samples if x['stage']=='confirm' and x['arm']==arm and x['batch']==int(b)]
            require([x['round'] for x in lines]==[1,2] and sum(len(x['timed_s']) for x in lines)==6,
                    'missing confirmation order')
        fp4=choice['fp4']
        ref=min(choice['vllm'],key=db.get)
        native=[x for x in samples if x['stage']=='confirm' and x['arm']=='native' and x['batch']==int(b)]
        require(len(native)==int(verified),'missing/duplicate native witness')
        output[b]=dict(fp4=fp4,vllm=ref,mean_s=db,native_verified=verified)
        if verified:
            native_s=native[0]['mean_s']
            output[b].update(vs_vllm=db[fp4]/db[ref],native_s=native_s,native_vs_vllm=native_s/db[ref])
    return output


class Group:
    def __init__(self,a,task):
        self.a=a
        self.task=task
        self.d=a.output/task
        self.inputs={}
        self.exact={}
        self.visit_ids=set()
        self.samples=[]
        self.caches={}
        self.last_end=0

    def reuse_tuning(self):
        owner=CACHE_OWNER
        if owner==self.task:
            return
        print(self.task,'requires identical',owner,'tuning and verified screen',flush=True)
        if self.a.dry_run:
            return
        # Read-only replay on this same campaign and device, including the
        # Saved line, file hashes and one already verified restart per arm.
        # No screen timings or decisions transfer to the new workload.
        source=Group(self.a,owner)
        for arm in SETTINGS:
            for stage in ('tune','screen'):
                source.visit(stage,0,arm,list(BATCHES),prior_only=True)
        self.caches=source.caches
        self.visit_ids.update(source.visit_ids)

    def check_restart(self,arm,cmd,settings):
        first=self.caches[arm]
        require(first['cmd']==tuning_flags(self.task,cmd) and first['settings']==settings,
                'restart changed launch command or settings')

    def check_visit(self,v,a,g,arm):
        d=v/self.task
        meta=read(d/'launch.json')
        cmd,settings,clients=configure(g,a)
        if self.a.audit:
            # Rebuild command lines using the interpreter and paths recorded
            # on the rented node. Never execute a recorded command.
            remote=Path(self.a.paths['release'])/'bench'
            if arm in EXACT:
                cmd[0]=self.a.paths['python']
            for client in clients:
                client[0]=self.a.paths['python']
                client[2]=str(remote/'client.py')
                client[client.index('--harness')+1]=str(remote)
        require(meta['server']==cmd and meta['settings']==settings and meta['clients']==clients,'arguments')
        require(meta['gpu']==self.a.device and meta['start']<meta['ready']<=meta['finish'],'timing or device')
        if a.round>0:
            require(self.last_end<=meta['start'],'reordered confirmations')
            self.last_end=meta['finish']
        stock=arm in SETTINGS
        extra={'boot_s':meta['ready']-meta['start'],'start':meta['start'],'end':meta['finish'],
               'exit_code':meta['exit_code']}
        if stock:
            cache=str(a.cache)
            require(cache==meta['flashinfer_cache'],'wrong directory')
            require(meta['before']==self.caches.get(arm,{}).get('hashes',{}),'tuning files changed')
            warm=a.stage!='tune'
            key,count,warnings=tuning_record(d,meta,warm)
            require(len(meta['after'])==1,'unexpected number of tuning files')
            check_stock_log((d/'server.log').read_text(errors='replace'),self.task,arm)
            if not warm:
                require(CACHE_OWNER==self.task,'tuning belongs to another task')
                self.caches[arm]=dict(hashes=meta['after'],count=count,finish=meta['finish'],
                                      cmd=cmd,settings=settings)
                require(not (d/'panel.jsonl').exists(),'unexpected tuning client')
                return
            first=self.caches[arm]
            self.check_restart(arm,cmd,settings)
            require(first['count']==count and meta['start']>=first['finish'],
                    'restart changed tuning process')
            require(warnings==0,'missing FP8 tuning coverage on restart')
            extra.update(configs_loaded=count,coverage_warnings=warnings,cache_sha=meta['after'][key])
        rows=normalize(read_panel(d),self.task,a.levels,stock,a.stage)
        ident=rows[0]['visit_id']
        require(ident not in self.visit_ids,'duplicate visit')
        self.visit_ids.add(ident)
        for r in rows:
            require(r['visit_id']==ident and r['campaign_run']==self.a.run_id and
                    r['sources_sha256']==self.a.client_hash and self.a.device.startswith(r['gpu_uuid']+','),
                    'visit binding')
            k=(a.stage,r['c'],r['kind'],r['rep'])
            identity=[r[f] for f in STOCK_ID]
            require(self.inputs.setdefault(k,identity)==identity,'input mismatch '+str(k))
            if not stock:
                witness=[r[f] for f in EXACT_ID]
                require(self.exact.setdefault(k,witness)==witness,'receipt, seeds or clipping mismatch '+str(k))
        for b in a.levels:
            group=[r for r in rows if r['c']==b]
            times=[r['s'] for r in group[1:]]
            self.samples.append(dict(visit=v.name,stage=a.stage,round=a.round,task=self.task,
                                 arm=arm,batch=b,warm_s=group[0]['s'],timed_s=times,
                                 mean_s=statistics.mean(times),**extra))

    def visit(self,stage,turn,arm,levels,prior_only=False):
        root=self.a
        g=arm_group(self.task,arm,levels)
        stock=arm in SETTINGS
        name=visit_name(stage,turn,arm)
        v=self.d/name
        # Use original paths when rerunning the audit away from the GPU.
        remote=Path(root.paths['output'])/self.task
        cache=remote.parent/CACHE_OWNER/'cache'/arm if stock else None
        a=SimpleNamespace(output=remote/name,side='stock' if stock else 'candidate',
            tree=None if stock else Path(root.paths['trees'])/arm,
            model=Path(root.paths['model']),stream=Path(root.paths['stream']),
            cache=cache,
            stage=stage,round=turn,levels=levels,dry_run=root.dry_run)
        print(time.strftime('%FT%TZ',time.gmtime()),self.task,name,levels,flush=True)
        if root.dry_run:
            run.run(g,a,root.run_id)
            return
        launch=v/self.task/'launch.json'
        if launch.exists() and read(launch).get('finish'):
            self.check_visit(v,a,g,arm)
            return
        require(not prior_only and not root.audit,f'complete visit required at {v}')
        if v.exists():
            # Preserve incomplete attempts. Never replace an admissible or
            # completed measurement, even if later checks reject it.
            require(root.retry,'incomplete visit, inspect it before using --retry')
            failed=self.d/(name+'-incomplete-'+uuid.uuid4().hex[:8])
            v.rename(failed)
            if stage=='tune' and a.cache.exists():
                a.cache.rename(failed/'incomplete-cache')
        if stock:
            if stage!='tune':
                self.check_restart(arm,*configure(g,a)[:2])
            require(run.cache_hashes(a.cache)==self.caches.get(arm,{}).get('hashes',{}),'stale tuning files')
        require(run.gpu('gpu=uuid,name,driver_version')==root.device,'GPU changed')
        require(root.deadline-time.time()>60,'insufficient time for another visit')
        save(self.d/'progress.json',dict(next_visit=name,task=self.task,levels=levels,start=time.time()))
        run.run(g,a,root.run_id)
        require(not run.gpu('compute-apps=pid'),'GPU still occupied')
        self.check_visit(v,a,g,arm)
        save(self.d/'visits.json',self.samples)
        save(self.d/'progress.json',dict(finished_visit=name,task=self.task,finish=time.time()))
        print('VALID',name,'samples',len(self.samples),flush=True)

    def execute(self):
        a=self.a
        if not a.dry_run and not a.audit:
            self.d.mkdir(exist_ok=True)
        if a.phase!='native':
            self.reuse_tuning()
            for step in schedule_screen(self.task):
                self.visit(*step,prior_only=a.phase not in ('screen','both'))
            if a.dry_run:
                # Demonstrate differing finalists in the two loads.
                pick={'8':dict(fp4='pilot-537',vllm=['compact','standard']),
                      '32':dict(fp4='fp4',vllm=['wide','standard'])}
            else:
                pick=selection(self.samples)
                print('SELECTION',self.task,json.dumps(pick),flush=True)
                location=self.d/'selection.json'
                if location.exists() or a.audit:
                    require(read(location)==pick,'different screen selection')
                else:
                    save(location,pick)
            if a.phase=='screen':
                return
        native=self.d/visit_name('confirm',0,'native')/self.task/'launch.json'
        verified=a.phase!='confirm-only' or native.exists() and read(native).get('finish')
        if verified:
            self.visit('confirm',0,'native',list(BATCHES))
        if a.phase=='native':
            return
        for step in schedule_confirm(pick):
            self.visit(*step)
        if not a.dry_run:
            summary=results(self.samples,pick,bool(verified))
            print('RESULT',self.task,json.dumps(summary),flush=True)
            location=self.d/('results.json' if verified else 'pending.json')
            if location.exists() or a.audit:
                require(read(location)==summary,'summary differs')
            else:
                save(location,summary)
            if not a.audit:
                save(self.d/'visits.json',self.samples)


def verify_setup(a,meta):
    if not a.dry_run and not a.audit:
        a.side='stock'
        run.verify_inputs(a)
        for arm in EXACT:
            a.tree=a.trees/arm
            a.side='candidate'
            run.verify_inputs(a)
            spec=read(a.release/'src'/arm/'variant517.json')
            require(spec==read(a.tree/'variant517.json'),'unexpected manifest '+arm)
            for path,digest in spec['files'].items():
                require(pin(a.tree/path)==digest,'changed source '+arm+'/'+path)
            for adapter in ('fixed.py','cached.py'):
                require(pin(a.tree/adapter)==pin(a.release/'bench'/adapter),'adapter mismatch '+adapter)
        require(not run.gpu('compute-apps=pid'),'GPU is busy')
        a.device=run.gpu('gpu=uuid,name,driver_version')
        require('B300' in a.device and '\n' not in a.device,'need a single B300')
    elif a.audit:
        a.device=meta['device']
    else:
        a.device='dry'
    a.client_hash=pin(a.release/'bench/client.py')
    names=('client.py','run.py','check_controls.py','reference.py','prompts.py',
           'fixed.py','cached.py','groups.json','stock_files.json')
    actual={f.name:pin(f) for f in [REF,HERE/'campaign.py',*(a.release/'bench'/k for k in names)]}
    for arm in EXACT:
        actual[arm+'/variant517.json']=pin(a.release/'src'/arm/'variant517.json')
    a.paths={k:str(getattr(a,k)) for k in ('output','trees','model','stream','release')}
    a.paths['python']=sys.executable
    if meta:
        require(meta['sources']==actual and meta['device']==a.device,'source or GPU drift')
        if a.audit:
            a.paths=meta['paths']
        else:
            require(a.paths==meta['paths'],'changed paths on resume')
        a.run_id=meta['campaign']
    else:
        a.run_id=uuid.uuid4().hex
        if not a.dry_run:
            a.output.mkdir(parents=True,exist_ok=True)
            save(a.output/'campaign.json',dict(campaign=a.run_id,device=a.device,paths=a.paths,
                        sources=actual,created=time.time(),deadline=a.deadline))


def expire(*args):
    raise TimeoutError('HTTP campaign timed out, allow time for offload and deletion')


def main():
    p=ArgumentParser(description=__doc__)
    for param in ['release','output','trees','model','stream']:
        p.add_argument('--'+param,type=lambda s:Path(s).resolve(),required=param in ('release','output'))
    p.add_argument('--phase',choices=['both','screen','confirm','native','confirm-only'],default='both')
    p.add_argument('--group',choices=[*SHAPES,'all'],default='all')
    p.add_argument('--deadline',type=int,help='Absolute UTC epoch seconds, before the rental cleanup deadline')
    p.add_argument('--retry',action='store_true',help='Preserve and replace incomplete visits after inspection')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--dry-run',action='store_true',help='Show commands only')
    mode.add_argument('--audit',action='store_true',help='Recompute the summary from completed records offline')
    a=p.parse_args()
    require(pin(REF)==REF_HASH,'wrong native archive')
    load_harness(a.release)
    if not a.audit and not all([a.model,a.trees,a.stream]):
        p.error('--model --trees and --stream are required to run')
    if not a.dry_run and not a.audit:
        if not a.deadline or a.deadline<=time.time()+60:
            p.error('require --deadline later than now + 60s')
        signal.signal(signal.SIGALRM,expire)
        signal.signal(signal.SIGTERM,expire)
        signal.setitimer(signal.ITIMER_REAL,a.deadline-time.time())
    marker=a.output/'campaign.json'
    if a.audit and not marker.exists():
        p.error('no campaign.json in output')
    verify_setup(a,read(marker) if marker.exists() and not a.dry_run else None)
    for task in SHAPES if a.group=='all' else [a.group]:
        Group(a,task).execute()


if __name__=='__main__':
    main()
