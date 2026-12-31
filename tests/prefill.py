"""CPU-only geometry, order and worker protocol tests with inert model doubles."""
from contextlib import nullcontext
from pathlib import Path
import json
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'bench'),str(ROOT/'bench/matched/cold')]
import prefill as bench

def schedules():
    bench.check_shapes()
    for b in bench.BATCHES:
        seen = [bytearray([1])+bytearray(16383) for _ in range(b)]
        for lo,hi,pos,width in bench.windows(b):
            assert (hi-lo)*width<=8192
            for i in range(lo,hi):
                for k in range(pos,pos+width):
                    seen[i][k]+=1
        assert all(row==b'\x01'*16384 for row in seen)
    for arm in ('fp4','pilot-537','native','vllm'):
        flags=['--setting','wide'] if arm=='vllm' else []
        cmd=[sys.executable,'-IBS',str(ROOT/'bench/prefill.py'),'--dry-run',
             '--arm',arm,'--stage','confirm','--stream','unused',*flags]
        for rev in (False,True):
            d=json.loads(subprocess.check_output(cmd+(['--reverse'] if rev else [])))
            assert d['input']==16384 and d['output']==0 and d['task']=='C16384'
            assert d['visits']==[[b,i] for b in ((8,1) if rev else (1,8)) for i in range(4)]



def inputs():
    import check
    assert (ROOT/'bench/prefill.py').read_bytes()==(ROOT/'bench/matched/cold/prefill.py').read_bytes()
    with patch.dict(sys.modules,{'numpy':NS()}):
        from prompts import Pool,seed_bytes
    pool=Pool.__new__(Pool)
    pool.win=[(5*book,j) for book,n in enumerate(check.DEV)
              for j in range((n-16383)//256+1)]
    draws={(t,b,i):list(map(list,w)) for t in bench.STAGES
           for b,i,w in bench.draw_windows(pool,seed_bytes('dev-c16384-v1'),t)}
    assert draws==check.assignments()
    assert len({tuple(k) for w in draws.values() for k in w})==81

class States:
    def __init__(self,n):
        self.shape=(n,4096)
    def clone(self):
        return self


class Runner:
    def __init__(self,budget):
        self.kv_cache_config=NS(kv_cache_groups=[NS(kv_cache_spec=NS(block_size=16))],
                                num_blocks=8300)
        self.requests=set()
        self.execute_model_state=None
        self.model=NS(compute_logits=self.forbidden)
        self.max_num_tokens=budget
        self.used=set()
        self.visits=[]

    def forbidden(self,*args):
        raise AssertionError('unexpected vocabulary or sampling operation')
    sample_tokens=forbidden

    def execute_model(self,step):
        assert step.finished_req_ids==self.requests and self.execute_model_state is None
        assert step.total_num_scheduled_tokens<=self.max_num_tokens
        self.requests=set(step.num_scheduled_tokens)
        for req in step.scheduled_new_reqs:
            assert len(req.prompt_token_ids)==16384 and req.num_computed_tokens==0
            assert step.num_scheduled_tokens[req.req_id]==16384
            visit=req.req_id.split('-')[1]
            if not self.visits or self.visits[-1]!=visit:
                self.used.clear()
                self.visits.append(visit)
            blocks,=req.block_ids
            assert len(set(blocks))==1024 and min(blocks)>0
            assert not self.used.intersection(blocks)
            self.used.update(blocks)
        h=States(len(self.requests))
        self.execute_model_state=NS(logits=self.model.compute_logits(h),sample_hidden_states=h)


def worker():
    # The real constructor is a dataclass. Emulate its required inputs.
    from dataclasses import make_dataclass
    req=make_dataclass('Request','req_id prompt_token_ids block_ids num_computed_tokens'.split())
    step=make_dataclass('Step','scheduled_new_reqs num_scheduled_tokens total_num_scheduled_tokens finished_req_ids'.split())
    modules={'torch':NS(inference_mode=nullcontext,
                        cuda=NS(device_count=lambda:1,get_device_capability=lambda _: (10,3),
                                get_device_properties=lambda _:NS(uuid='gpu-test')),
                        cat=lambda xs:States(sum(v.shape[0] for v in xs)),
                        isfinite=lambda x:NS(all=lambda:NS(item=lambda:True))),
             'vllm':NS(SamplingParams=NS),
             'vllm.v1.core.sched.output':NS(CachedRequestData=NS(make_empty=lambda:None),
                                             SchedulerOutput=step,NewRequestData=req)}
    inputs=[(b,[[0]*16384 for _ in range(b)]) for b in (1,8,8,1)]
    with patch.dict(sys.modules,modules),patch.object(bench,'measure',lambda _,f:(f(),{})):
        for budget,_,_ in bench.SETTINGS.values():
            runner=Runner(budget)
            result=bench.stock_worker(NS(model_runner=runner),inputs,budget)
            assert [x['steps'] for x in result]==[1,131072//budget,131072//budget,1]
            assert all(x['gpu']=='gpu-test' and x['block_size']==16 and sum(x['bypass_rows'])==b
                       for x,(b,_) in zip(result,inputs,strict=True))
            assert runner.model.compute_logits==runner.forbidden
            assert runner.visits==['0','1','2','3']
            assert runner.execute_model_state is None


if __name__=='__main__':
    schedules()
    worker()
    inputs()
    print('Checked both cold batches, exact shape coverage, isolated KV blocks, step order and head bypass with a simulated worker.')

