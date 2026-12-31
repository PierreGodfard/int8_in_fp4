"""Repeat the stock-only B300 controls in their recorded order on a new device."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import uuid

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run import TASKS,run,verify_inputs
from check_controls import compare

SCHEDULE=[('P2',32768,0),('P2',32768,1),('P3',32768,0),('P3',32768,1),
          ('P2',16384,0),('P2',16384,1),('P2',32768,1),('P2',16384,1),
          ('P3',32768,1),('P2',32768,1)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('model','stream','output'):
        p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    args.side='stock'
    root=args.output
    if not args.dry_run:
        verify_inputs(args)
        root.mkdir(parents=True)
    rid=uuid.uuid4().hex
    for i,(task,budget,saved) in enumerate(SCHEDULE,1):
        args.output=root/f'{i:02d}'
        args.cache=root/'tuning'/f'{task}-{budget}'
        if not args.dry_run and bool(list(args.cache.rglob('*.json')))!=bool(saved):
            raise RuntimeError(f'Unexpected FlashInfer file state on visit {i}')
        group=deepcopy(TASKS[task])
        flags=group['flags']
        flags[flags.index('--max-num-batched-tokens')+1]=str(budget)
        group['clients']=[[task,'--label','stock','--levels','8']+(['32'] if task=='P2' else [])]
        run(group,args,rid)
    if not args.dry_run:
        for r in compare(root,SCHEDULE):
            print(f"visit {r['visit']} {r['task']} batch {r['batch']}  {r['mean_s']:.4f} s  {r['vs_vllm']:.3f}x")

if __name__=='__main__':
    main()
