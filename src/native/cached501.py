"""Fast path for a closed batch of equal-length cached turns. Fallback is StreamEngine."""
import numpy as np
import torch


def eligible(pool, jobs):
    if (not jobs or pool.active or pool.automatic or len(jobs)!=len(pool.pending) or
            not all(x is y for x,y in zip(jobs,pool.pending)) or pool.m.bits!=6 or pool.context<=1026):
        return False
    first=jobs[0]
    if first.prefix is None:
        return False
    lo,prefix=pool.prefixes[first.prefix]
    for index,r in enumerate(jobs):
        if (r.stops or r.prefix is None or len(r.prompt)!=len(first.prompt) or
                r.budget!=first.budget or (r.seed is None)!=(first.seed is None)):
            return False
        slot,pre=pool.prefixes[r.prefix]
        if slot!=lo+index or len(pre)!=len(prefix):return False
    return True


@torch.inference_mode()
def run_closed(pool,jobs):
    # submit() already checked the exact prefix tuple, slot ownership and context.
    first=jobs[0]
    lo,prefix=pool.prefixes[first.prefix]
    p,o=len(first.prompt),first.budget
    pool.pending.clear()
    engine=pool.engine
    binding=(pool.cache[0][0].data_ptr(),lo,len(jobs),p,o,len(prefix))
    if getattr(engine,'binding501',None)!=binding:
        # A captured graph owns pointers into the cache. Never replay across bindings.
        engine.graph=None
        engine.c=0
        engine.p,engine.o=p,o
        engine.prefill_batch=max(1,min(engine.max_batch501,engine.tokens501//p))
        engine.resident501=pool._rows(lo,lo+len(jobs))
        engine.binding501=binding
    seeds=None if first.seed is None else [r.seed for r in jobs]
    # Priming may have used the default stream. The final CPU copy in generate
    # completes before the HTTP service can admit another request.
    engine.stream.wait_stream(torch.cuda.current_stream())
    tokens=engine.generate(np.asarray([r.prompt for r in jobs],dtype='<i4'),seeds,
                           prefix501=len(prefix))
    for i,r in enumerate(jobs):
        r.output=tokens[i].tolist()
        r.reason='length'
        r.slot=lo+i
        r.cursor=p+o-1
    pool.hits+=len(jobs)
    pool.reused+=len(prefix)*len(jobs)
    pool.closed501=getattr(pool,'closed501',0)+1
