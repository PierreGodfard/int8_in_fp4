"""Run matched HTTP batches. Only verified vLLM restarts supply ratios."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys
import uuid

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run import GROUPS,run,verify_inputs
from client import FIXED,VISITS
from check_controls import tuning_record

def order():
    # Take the process order only. The original visits never supply timings for a new comparison.
    visits={}
    group_for={c[0]:g for g in GROUPS for c in g['clients']}
    with (HERE.parent/'results/http.csv').open() as f:
        for r in csv.DictReader(f):
            if r['series']!='B':
                continue
            visit=int(r['visit'].split('-')[1])
            entry=(r['engine'],group_for[r['task']])
            if visits.setdefault(visit,entry)!=entry:
                raise ValueError('One visit maps to several server groups')
    if set(visits)!=set(range(1,34)):
        raise ValueError('Unexpected visit schedule')
    return [visits[i] for i in sorted(visits)]

def cells(root,arm):
    rows={}
    for g in GROUPS:
        d=root/arm/g['clients'][0][0]
        meta=json.loads((d/'launch.json').read_text())
        if not meta.get('finish'):
            raise ValueError(f'{d} incomplete')
        with (d/'panel.jsonl').open() as f:
            for r in map(json.loads,f):
                task,c,mode,kind,rep=(r[k] for k in ('shape','c','mode','kind','rep'))
                key=(task,c,mode,kind,rep)
                if key in rows or not r['ok'] or not math.isfinite(r['s']) or r['s']<=0:
                    raise ValueError(f'Invalid observation {arm} {key}')
                p,o=(15900,250) if task=='P4' else FIXED[task][:2]
                usage=r['usage']
                if (r['p'],r['o'],usage['prompt_tokens'],usage['completion_tokens'])!=(p,o,p*c,o*c):
                    raise ValueError(f'Length mismatch {arm} {key}')
                if arm=='vllm':
                    met={s.split('{')[0]:float(s.split()[-1]) for s in r['stock_metrics']}
                    if any(met['vllm:'+k]!=0 for k in ('num_preemptions_total','request_num_preemptions_sum','external_prefix_cache_hits_total')):
                        raise ValueError(f'Unexpected preemptions or external reuse {key}')
                    if task!='P4' and r['prefix_hit_tokens']!=0:
                        raise ValueError(f'Unexpected cache state {key}')
                elif r['audit']!=0 or r['counts']['unresolved']!=0:
                    raise ValueError(f'Unresolved audit {arm} {key}')
                if task=='P4' and r['hit_tokens']!=c*(14992 if arm=='vllm' else 15000):
                    raise ValueError(f'Unexpected credited prefix size {arm} {key}')
                rows[key]=r
    return rows

def check_restart(root,g):
    name=g['clients'][0][0]
    first,second=[root/stage/name for stage in ('tune','vllm')]
    fresh,saved=[json.loads((d/'launch.json').read_text()) for d in (first,second)]
    for attr in ('gpu','server','settings','clients','flashinfer_cache'):
        if fresh[attr]!=saved[attr]:
            raise ValueError(f'Changed {attr} between tuning and restart for {name}')
    args=saved['server']
    if args[3:]!=g['flags'] or args[args.index('--max-num-batched-tokens')+1]!='32768':
        raise ValueError('Unexpected reference settings')
    if not fresh['finish']<=saved['start'] or fresh['after']!=saved['before']:
        raise ValueError('Wrong restart order or cache contents')
    if tuning_record(first,fresh,False)[:2]!=tuning_record(second,saved,True)[:2]:
        raise ValueError('Loaded a different tuning file or count')

def check(root,control='previous',restart=False):
    observations={a:cells(root,a) for a in ('vllm',control,'fp4')}
    if restart:
        for g in GROUPS:
            check_restart(root,g)
    keys={(c[0],int(n),m,kind,idx) for g in GROUPS for c in g['clients'] for n in c[4:]
          for m in ((1,) if c[0]=='P4' else FIXED[c[0]][2]) for kind,idx in VISITS}
    if len(keys)!=104 or any(set(rs)!=keys for rs in observations.values()):
        raise ValueError('Incomplete panel')
    for k in keys:
        for field in ('gpu_uuid','trial','input_sha256','windows','corpus_sha256'):
            if len({a[k][field] for a in observations.values()})!=1:
                raise ValueError(f'Mismatched {field} at {k}')
        p=observations[control][k]
        q=observations['fp4'][k]
        for field in ('seed_sha256','canonical_request_sha256','receipts_sha256','counts'):
            if p[field]!=q[field]:
                raise ValueError(f'Exact service mismatch in {field} at {k}')
    if len({r['gpu_uuid'] for a in observations.values() for r in a.values()})!=1:
        raise ValueError('Multiple devices')
    with (root/'comparison.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['task','batch','mode','engine','mean_s','vs_restarted_vllm'])
        for k in sorted({k[:3] for k in keys}):
            avg={a:mean(rs[(*k,'timed',i)]['s'] for i in range(3)) for a,rs in observations.items()}
            for arm,t in avg.items():
                writer.writerow([*k,arm,t,t/avg['vllm'] if restart else None])
    print('All exact responses and clipping counters matched. Results in',root/'comparison.csv')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('model','stream','fp4','output'):
        ap.add_argument('--'+name,type=Path,required=True)
    control=ap.add_mutually_exclusive_group(required=True)
    control.add_argument('--native',type=Path,help='Compare against the native integer service')
    control.add_argument('--previous',type=Path,help='Compare against the older FP4 build')
    ap.add_argument('--restart-stock',action='store_true',
                    help='Tune in a separate process for each group, then load its file for measurement')
    ap.add_argument('--dry-run',action='store_true')
    args=ap.parse_args()
    root=args.output
    if not args.dry_run:
        root.mkdir(parents=True)
    rid=uuid.uuid4().hex
    checked=set()
    other='native' if args.native else 'previous'
    for arm,g in order():
        if arm=='previous':
            arm=other
        args.output=root/arm
        args.side='stock' if arm=='vllm' else 'candidate'
        args.cache=root/'tuning' if arm=='vllm' else None
        args.tree=None if arm=='vllm' else getattr(args,arm)
        if arm not in checked and not args.dry_run:
            verify_inputs(args)
            if args.tree:
                manifest=json.loads((args.tree/'variant517.json').read_text())
                expected=HERE.parent/'src'/arm/'variant517.json'
                if manifest!=json.loads(expected.read_text()):
                    raise ValueError(f'Wrong tree for {arm}')
            checked.add(arm)
        if arm=='vllm' and args.restart_stock:
            name=g['clients'][0][0]
            args.cache=root/'tuning'/name
            args.output=root/'tune'
            run(g,args,rid)
            args.output=root/'vllm'
        run(g,args,rid)
        if arm=='vllm' and args.restart_stock and not args.dry_run:
            check_restart(root,g)
    if not args.dry_run:
        check(root,other,args.restart_stock)

if __name__=='__main__':
    main()
