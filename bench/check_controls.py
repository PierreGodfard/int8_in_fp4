"""Check an interleaved vLLM sensitivity run before comparing same-device visits."""
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean
from reference import normalize_visits


def tuning_record(d,meta,saved):
    """Verify the process actually used the file reported by FlashInfer."""
    if bool(meta['before'])!=bool(saved):
        raise ValueError(f'Unexpected initial tuning state in {d}')
    log=(d/'server.log').read_text(errors='replace')
    updates=re.findall(r'(Saved|Loaded) (\d+) configs (?:to|from) (.+?\.json)(?=\s|$)',log)
    if len(updates)!=1:
        raise ValueError(f'Missing or ambiguous FlashInfer evidence in {d}')
    action,count,name=updates[0]
    count=int(count)
    if count<=0 or action!=('Loaded' if saved else 'Saved'):
        raise ValueError('Tuning action mismatch')
    key=str(Path(name).relative_to(meta['flashinfer_cache']))
    if key not in meta['after'] or saved and meta['before']!=meta['after']:
        raise ValueError('Tuning file hash mismatch')
    return key,count,log.count('No tuned config covers fp8_gemm')


def compare(root, schedule):
    gpu=None
    state={}
    inputs={}
    results=[]
    for visit,(task,budget,saved) in enumerate(schedule,1):
        d=root/f'{visit:02d}'/task
        meta=json.loads((d/'launch.json').read_text())
        if 'finish' not in meta or not meta['start']<meta['ready']<meta['finish']:
            raise ValueError(f'Unfinished visit {visit}')
        if gpu is None:
            gpu=meta['gpu']
        if meta['gpu']!=gpu:
            raise ValueError('Changed GPU')
        args=meta['server']
        if int(args[args.index('--max-num-batched-tokens')+1])!=budget or '--no-enable-prefix-caching' not in args:
            raise ValueError('Server configuration mismatch')
        cache=meta['flashinfer_cache']
        if state.get(cache,{})!=meta['before']:
            raise ValueError(f'Unexpected initial tuning state on visit {visit}')
        _,count,warnings=tuning_record(d,meta,saved)
        state[cache]=meta['after']
        rows=[json.loads(line) for line in (d/'panel.jsonl').read_text().splitlines()]
        levels=[8,32] if task=='P2' else [8]
        order=[(task,b,k,i) for b in levels for k,i in [('warm',0),('timed',0),('timed',1),('timed',2)]]
        if [(r['shape'],r['c'],r['kind'],r['rep']) for r in rows]!=order:
            raise ValueError('Unexpected requests')
        for ident,r in zip(order,rows,strict=True):
            fields=['trial','corpus_sha256','windows','canonical_request_sha256','seed_sha256','usage']
            data=[r[k] for k in fields]
            if inputs.setdefault(ident,data)!=data or not r['ok'] or r['prefix_hit_tokens']!=0:
                raise ValueError(f'Draw mismatch, cache hit or failed request {ident}')
            if not gpu.startswith(r['gpu_uuid']+',') or not math.isfinite(r['s']) or r['s']<=0:
                raise ValueError('Invalid device binding or timing')
            metrics={x.split('{')[0]:float(x.split()[-1]) for x in r['stock_metrics']}
            if any(metrics['vllm:'+k]!=0 for k in ['num_preemptions_total','request_num_preemptions_sum','external_prefix_cache_hits_total','prefix_cache_hits_total']):
                raise ValueError('Unexpected reuse or preemption')
        for b in levels:
            warm,t1,t2,t3=[r['s'] for r in rows if r['c']==b]
            t=mean([t1,t2,t3])
            results.append(dict(visit=visit,task=task,batch=b,budget=budget,state='saved' if saved else 'fresh',
                loaded=count if saved else 0,written=0 if saved else count,
                warnings=warnings,warm_s=warm,
                rep1_s=t1,rep2_s=t2,rep3_s=t3,mean_s=t))
    normalize_visits(results)
    with (root/'comparison.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,results[0].keys())
        out.writeheader()
        out.writerows(results)
    return results
