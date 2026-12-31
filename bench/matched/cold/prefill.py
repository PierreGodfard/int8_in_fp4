"""Experimental offline benchmark. Dedicated processes only, never an HTTP server.

Measure prepared batches through model forward and KV writes. No vocabulary
head or sampler. GPU validation is required before reporting results.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import math
import time

HERE = Path(__file__).resolve().parent
P = 16384
DRIVER = 'cold-541-v1'
STAGES = ('tune','screen','confirm')
BATCHES = (1, 8)
SETTINGS = {'standard': (32768, 1024, .95), 'compact': (32768, 64, .85),
            'wide': (65536, 64, .85)}
PAIRS = ((4096,6144), (4096,4096), (4096,28672), (14336,4096))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def windows(batch):
    """BOS has a separate wide path. Tile the rest using the frozen plans."""
    require(batch in BATCHES, 'unexpected batch')
    first = 1
    for width in (2048,)*7 + (1535, 512):
        for lo in range(0, batch, 4):
            yield lo, min(batch, lo+4), first, width
        first += width
    require(first == P, 'incomplete prefill')


def check_shapes():
    shapes = json.loads((HERE.parent/'calibration/served-shapes.json').read_text())
    for b in BATCHES:
        next_pos = [1]*b
        rows = {3*b}  # wide projections use three signed-byte planes
        for lo, hi, first, width in windows(b):
            for i in range(lo, hi):
                require(next_pos[i] == first, 'overlap or gap')
                next_pos[i] += width
            rows.add((hi-lo)*width)
        require(next_pos == [P]*b, 'tail mismatch')
        for m in rows:
            for k,n in PAIRS:
                require([m,k,n] in shapes, f'unregistered projection {(m,k,n)}')


def measure(torch, forward):
    # Keep host/worker timing and device intervals separate.
    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.synchronize()
    start = time.perf_counter()
    begin.record()
    last = forward()
    end.record()
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    event = begin.elapsed_time(end)/1000
    if not (math.isfinite(elapsed) and 0 < event <= elapsed+.002):
        raise RuntimeError('invalid paired clocks')
    return last, dict(worker_s=elapsed, event_s=event, end_utc=time.time())


def exact_forward(torch, model, cache, ids):
    b = len(ids)
    r = model.embedding[ids[:,0]]
    a = model.wide_norm(r,6)
    for layer, kv in zip(model.layers,cache,strict=True):
        r,a = model.wide_layer(layer,r,a,kv)
    last = []
    for lo, hi, first, width in windows(b):
        n = hi-lo
        r = model.embedding[ids[lo:hi,first:first+width].reshape(-1)]
        r,a = model.norm(r,6)
        pos = torch.arange(first,first+width,device='cuda',dtype=torch.int32).repeat(n)
        req = torch.arange(n,device='cuda',dtype=torch.int32).repeat_interleave(width)
        for layer, kv in zip(model.layers,cache,strict=True):
            r,a = model.layer(layer,r,a,tuple(v[lo:hi] for v in kv),
                              pos,req,width+1,first=first)
        if first+width == P:
            last.append(a.view(n,width,-1)[:,-1].clone())
    return torch.cat(last)


def exact(args, batches):
    import torch
    import numpy as np
    sys.path.insert(0,str(args.tree.resolve()))
    from engine import Model, bundle_dir, MANIFEST
    import engine
    require(Path(engine.__file__).resolve()==args.tree.resolve()/'engine.py','wrong model import')
    require(torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(10,3),
            'expected one B300')
    proof = dict(gpu=str(torch.cuda.get_device_properties(0).uuid),
                 variant=hashlib.sha256((args.tree/'variant517.json').read_bytes()).hexdigest(),
                 enrollment=MANIFEST,
                 plans=hashlib.sha256((Path(os.environ['PLANS517'])/'plans.json').read_bytes()).hexdigest()
                    if args.arm!='native' else None)
    with torch.inference_mode():
        model = Model(bundle_dir(),6)
        require(len(model.layers)==32 and model.tab['cos'].shape[0]>=P
                and model.tab['sin'].shape[0]>=P, 'incompatible enrollment')
        output = []
        for batch, prompts in batches:
            ids = torch.from_numpy(np.asarray(prompts,dtype=np.int32)).pin_memory()
            cache = model.cache(batch,P-1)
            model.counters.zero_()
            last, times = measure(torch,lambda: exact_forward(
                torch,model,cache,ids.to(device='cuda',dtype=torch.long,non_blocking=True)))
            require(tuple(last.shape)==(batch,4096) and last.dtype==torch.int8,
                    'missing final integer states')
            require(len(cache)==32 and all(tuple(rec.shape)==(batch,P-1,8,160)
                    and tuple(k.shape)==tuple(v.shape)==(batch,8,128)
                    for rec,k,v in cache), 'wrong cache geometry')
            counters = model.counters.cpu()
            require(not counters[:,256].any().item(),'inference audit failure')
            require(not counters[2].any().item(),'unexpected decode activity')
            # Separate digest per layer. Both wide slots and all ordinary
            # positions are initialized at this point. No host copies in timer.
            def digest(tensors):
                h = hashlib.sha256()
                for t in tensors:
                    h.update(memoryview(t.contiguous().cpu().numpy()).cast('B'))
                return h.hexdigest()
            output.append(dict(**times,**proof,last=digest([last]),kv=list(map(digest,cache)),
                               clips=counters[:,:256].sum(1).tolist()))
            del cache,last
        return output


def stock_worker(worker, batches, budget):
    """Single idle vLLM 0.32.0 V1 worker, used only for these forward passes."""
    import torch
    from unittest.mock import patch
    from inspect import signature
    from vllm import SamplingParams
    from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput

    if torch.cuda.device_count()!=1 or torch.cuda.get_device_capability(0)!=(10,3):
        raise RuntimeError('expected one B300')
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    runner = worker.model_runner
    group, = runner.kv_cache_config.kv_cache_groups
    block = group.kv_cache_spec.block_size
    if 16384 % block or runner.requests or runner.execute_model_state is not None:
        raise RuntimeError('expected idle single-group Llama runner')
    blocks = 16384//block
    if runner.max_num_tokens < budget:
        raise RuntimeError('configured prefill budget too small')
    previous = set()
    output = []
    # In the pinned runner, execute_model calls compute_logits after gathering
    # the last hidden states. Intercept that call before the vocabulary head.
    # Model requests never enter generate(), sample_tokens() or a decode step.
    bypass=[]
    def no_head(h, *args, **kwargs):
        bypass.append(tuple(h.shape))
        return None
    with torch.inference_mode(), patch.object(runner.model,'compute_logits',new=no_head), \
            patch.object(runner,'sample_tokens',side_effect=RuntimeError('sampling is forbidden')):

        for visit,(batch,prompts) in enumerate(batches):
            if batch*blocks >= runner.kv_cache_config.num_blocks:
                raise RuntimeError('insufficient disjoint KV blocks')
            steps = []
            stride = budget//16384
            for offset in range(0,batch,stride):
                reqs = []
                for i in range(offset,min(batch,offset+stride)):
                    # Reserve block zero. Each sequence owns disjoint storage.
                    ids = list(range(1+i*blocks,1+(i+1)*blocks))
                    fields = dict(
                        req_id=f'cold-{visit}-{i}',prompt_token_ids=prompts[i],
                        mm_features=[],sampling_params=SamplingParams(temperature=0),
                        pooling_params=None,block_ids=(ids,),num_computed_tokens=0,
                        lora_request=None,prompt_embeds=None,prompt_is_token_ids=None,
                        prefill_token_ids=prompts[i])
                    reqs.append(NewRequestData(**{k:v for k,v in fields.items()
                                              if k in signature(NewRequestData).parameters}))
                counts = {r.req_id:16384 for r in reqs}
                fields = dict(
                    scheduled_new_reqs=reqs,scheduled_cached_reqs=CachedRequestData.make_empty(),
                    num_scheduled_tokens=counts,total_num_scheduled_tokens=sum(counts.values()),
                    scheduled_spec_decode_tokens={},scheduled_encoder_inputs={},
                    num_common_prefix_blocks=[0],finished_req_ids=previous,
                    free_encoder_mm_hashes=[],scheduled_encoder_input_stats=None,
                    preempted_req_ids=set(),new_block_ids_to_zero=None,has_sync_kv_loads=False,
                    kv_cache_block_copies=None,kv_connector_block_state=None,
                    num_spec_tokens_to_schedule=0,ec_manager_metadata=None)
                steps.append(SchedulerOutput(**{k:v for k,v in fields.items()
                                             if k in signature(SchedulerOutput).parameters}))
                previous = set(counts)

            bypass.clear()
            def forward():
                values = []
                for step in steps:
                    result = runner.execute_model(step)
                    state = runner.execute_model_state
                    if result is not None or state is None or state.logits is not None:
                        raise RuntimeError('unexpected output from prefill-only worker')
                    values.append(state.sample_hidden_states.clone())
                    # This private worker owns the steps. There is no pending
                    # sampler or engine-side request to complete.
                    runner.execute_model_state = None
                    del state
                return torch.cat(values)
            last,times = measure(torch,forward)
            if tuple(last.shape)!=(batch,4096) or not torch.isfinite(last).all().item():
                raise RuntimeError('invalid final hidden states')
            expected = [(len(s.scheduled_new_reqs),4096) for s in steps]
            if bypass != expected or sum(s.total_num_scheduled_tokens for s in steps)!=batch*16384:
                raise RuntimeError('mismatched prefill schedule or vocabulary bypass')
            output.append(dict(**times,steps=len(steps),gpu=uuid,
                               bypass_rows=[a[0] for a in bypass],block_size=block))
    return output


def check_startup(guard):
    """A cache miss may populate its natural key. Never time that launch."""
    import re
    sys.stdout.flush()
    sys.stderr.flush()
    root=Path(os.environ['VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR'])
    require(root==Path(guard['cache']),'guard cache mismatch')
    text=Path(guard['log']).read_text(errors='replace')
    text=re.sub(r'\x1b\[[0-9;]*m','',text)
    events=re.findall(r'(Loaded|Saved) (\d+) configs (?:to|from) (.+?\.json)(?=\s|$)',text)
    require(len(events)==1,'need exactly one FlashInfer load or save before timing')
    kind,count,path=events[0]
    key=str(Path(path).relative_to(root))
    require(re.fullmatch(r'[0-9a-f]{64}/autotune_configs(?:_dp0_rank0)?\.json',key),
            'unexpected FlashInfer key layout')
    now={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest()
         for f in root.rglob('*.json')}
    require(int(count)>0 and key in now,'no configurations available')
    if kind=='Loaded':
        require(now==guard['before'] and
                dict(file=key,count=int(count),hash=now[key])==guard['expected'],
                'unverified FlashInfer load')
        require('No tuned config covers fp8_gemm' not in text,'uncovered FP8 operation at startup')
        return True
    require(guard['allow_new'] and key not in guard['before'] and
            now=={**guard['before'],key:now[key]},'unexpected FlashInfer retune')
    print('C16384_COLD_STARTUP_ONLY',flush=True)
    return False


def stock(args,batches):
    import vllm
    require(vllm.__version__.split('+')[0]=='0.32.0','runner adapter is version-specific')
    budget,cap,fraction = SETTINGS[args.setting]
    llm = vllm.LLM(model=str(args.model), max_model_len=P, tensor_parallel_size=1,
        quantization='modelopt',kv_cache_dtype='fp8_e4m3',attention_backend='FLASHINFER',
        attention_config={'disable_flashinfer_q_quantization':True},performance_mode='throughput',
        max_num_seqs=cap,max_num_batched_tokens=budget,gpu_memory_utilization=fraction,
        enable_prefix_caching=False,compilation_config={'cudagraph_mode':'FULL_DECODE_ONLY',
                                                       'max_cudagraph_capture_size':cap})
    if args.stage=='tune':
        # FlashInfer writes the config in engine startup. Validate that file
        # separately from timed workers. Do not submit requests in this launch.
        return []
    guard=os.environ.get('PREFILL541_GUARD')
    if guard and not check_startup(json.loads(guard)):
        return None
    result, = llm.collective_rpc(stock_worker,args=(batches,budget))
    return result


def draw_windows(pool, seed, stage):
    # Freeze one order for all launches and all stages. At PG-19 stride 256,
    # selecting every 64th starting point avoids any token overlap.
    used=set()
    for phase in STAGES:
        for b in BATCHES:
            for i in range(1 if phase=='tune' else 4):
                draw=[]
                for w in pool.draw(seed,f'C16384|{phase}|{b}|{i}'):
                    if w[1]%64 or w in used:continue
                    draw.append(w)
                    used.add(w)
                    if len(draw)==b:break
                require(len(draw)==b,'insufficient disjoint development windows')
                if phase==stage:yield b,i,draw
        if phase==stage:return


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=['fp4','pilot-537','native','vllm'],required=True)
    p.add_argument('--setting',choices=SETTINGS)
    p.add_argument('--stage',choices=['screen','confirm','tune'],required=True)
    p.add_argument('--reverse',action='store_true')
    p.add_argument('--batches',choices=['1','8','1,8'],default='1,8')
    p.add_argument('--stream',type=Path,required=True)
    p.add_argument('--model',type=Path)
    p.add_argument('--tree',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--dry-run',action='store_true')
    args = p.parse_args()
    check_shapes()
    fp8 = args.arm=='vllm'
    require(fp8 == bool(args.setting),'choose a setting only for vLLM')
    require(args.stage!='tune' or fp8,'tuning only applies to vLLM')
    order = tuple(map(int,args.batches.split(',')))
    if args.reverse:order=order[::-1]
    visits = [] if args.stage=='tune' else [(b,i) for b in order for i in range(4)]
    if args.dry_run:
        print(json.dumps(dict(task='C16384',input=P,output=0,visits=visits,
                              arm=args.arm,setting=args.setting,stage=args.stage)))
        return
    require(args.output and not args.output.exists(),'use a fresh output file')
    sys.path.insert(0,str(HERE))
    from run import verify_inputs
    from prompts import Pool,load_stream,seed_bytes
    args.side = 'stock' if fp8 else 'candidate'
    require(args.model if fp8 else args.tree,'missing model or prepared tree')
    if fp8:
        require(os.getenv('VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR'),'set tuning directory')
    else:
        spec = (HERE.parent/'src'/args.arm/'variant517.json').read_bytes()
        require(json.loads(spec)==json.loads((args.tree/'variant517.json').read_bytes()),
                'wrong source manifest')
        for name,sha in json.loads(spec)['files'].items():
            with (args.tree/name).open('rb') as f:
                require(hashlib.file_digest(f,'sha256').hexdigest()==sha,'changed source '+name)
    verify_inputs(args)
    stream,meta = load_stream(args.stream)
    pool = Pool(stream,meta,P,'dev')
    batches,records = [],[]
    # Assign inputs in canonical order even if timing order is reversed.
    for batch,i,draw in draw_windows(pool,seed_bytes('dev-c16384-v1'),args.stage):
        if (batch,i) not in visits:continue
        ids=[pool.prompt(w) for w in draw]
        require(len(ids)==batch and all(len(x)==P and x[0]==128000 and
                min(x)>=0 and max(x)<128256 for x in ids),'invalid prompt')
        batches.append((batch,ids))
        records.append(dict(driver=DRIVER,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                            windows=draw,task='C16384',arm=args.arm,setting=args.setting,stage=args.stage,
                            batch=batch,draw=i,warm=(i==0),input_tokens=batch*P,output_tokens=0,
                            input_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest()))
    ordering = [sorted(visits).index(v) for v in visits]
    batches = [batches[i] for i in ordering]
    times = stock(args,batches) if fp8 else exact(args,batches)
    if times is None:
        require(fp8 and args.stage=='screen','unexpected startup-only result')
        args.output.touch(exist_ok=False)
        return
    require(len(times)==len(visits),'incomplete timed visits')
    with args.output.open('x') as f:
        for index,t in zip(ordering,times,strict=True):
            f.write(json.dumps(dict(**records[index],**t))+'\n')


if __name__=='__main__':
    main()
