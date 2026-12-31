"""Incremental S' serving. A resident slot owns its packed KV, absolute cursor and sampler seed."""
from dataclasses import dataclass, field
from itertools import groupby
import secrets
import numpy as np
import torch
from law_a import TILES

@dataclass
class Request:
    prompt: tuple
    budget: int
    seed: int | None
    stops: frozenset
    prefix: str | None = None
    output: list = field(default_factory=list)
    cursor: int = 0
    slot: int = -1
    reason: str | None = None

class StreamEngine:
    def __init__(self,engine,slots,context,chunk=256,automatic=False):
        if not 1<=context<=16384 or slots<1 or chunk<1: raise ValueError("invalid pool")
        self.engine=engine
        self.m=engine.model
        self.law=engine.law
        self.context=context
        self.chunk=chunk
        self.cache=self.m.cache(slots,max(1,context-2))
        self.free=set(range(slots))
        self.prefixes={}
        self.automatic=automatic
        self.history={}
        self.active={}
        self.pending=[]
        self.queries=self.hits=self.reused=0

    def _ids(self,ids):
        a=tuple(ids)
        if not a:
            raise ValueError("expected nonempty token IDs")
        # The enrolled head has fixed vocabulary size throughout the request.
        limit=len(self.m.head)
        for t in a:
            if type(t) is not int or not 0<=t<limit:
                raise ValueError("expected nonempty token IDs")
        return a

    def _rows(self,lo,hi):
        return [tuple(t[lo:hi] for t in layer) for layer in self.cache]

    def _wide(self,group):
        slots=[r.slot for r in group]
        layers=self._rows(slots[0],slots[-1]+1)
        ids=torch.tensor([r.prompt[0] for r in group],device="cuda")
        r=self.m.embedding[ids]
        a=self.m.wide_norm(r,6)
        for l,cache in zip(self.m.layers,layers):r,a=self.m.wide_layer(l,r,a,cache)
        return a

    def _step_rows(self,group,ids,positions):
        """Adjacent slots share matrix products. Absolute positions can differ within the group."""
        n,width=len(group),len(ids[0])
        starts517=tuple(positions)
        positions=torch.tensor(positions,device="cuda",dtype=torch.int32)
        pos=(positions[:,None]+torch.arange(width,device="cuda",dtype=torch.int32)).flatten()
        req=torch.arange(n,device="cuda",dtype=torch.int32).repeat_interleave(width)
        r=self.m.embedding[torch.tensor(ids,device="cuda").flatten()]
        r,a=self.m.norm(r,6)
        for layer,kv in zip(self.m.layers,self._rows(group[0].slot,group[-1].slot+1)):
            # Split-KV reads a separate absolute position for each active row.
            length=0 if width==1 and self.m.bits==6 and kv[0].shape[1]>1024 else width+1
            r,a=self.m.layer(layer,r,a,kv,pos,req,length,first=-1,starts517=starts517)
        return a.reshape(n,width,-1)[:,-1].contiguous()

    @torch.inference_mode()
    def prepare_many(self,prompts,reserve=1):
        prompts=[self._ids(x) for x in prompts]
        if reserve<1 or any(len(x)+reserve+1>self.context for x in prompts):
            raise ValueError("prefix leaves insufficient room for a turn")
        if len(prompts)>len(self.free):raise BufferError("resident prefix pool full")
        handles=[]
        jobs=[]
        slots=sorted(self.free)[:len(prompts)]
        for slot,p in zip(slots,prompts):
            self.history.pop(slot,None)
            jobs.append(Request(p,0,None,frozenset(),slot=slot))
        for group in self._runs(jobs,lambda r:len(r.prompt)):
            self._wide(group)
            for start in range(1,len(group[0].prompt),self.chunk):
                self._step_rows(group,[r.prompt[start:start+self.chunk] for r in group],[start]*len(group))
        self.engine.read_audit()
        for r in jobs:
            handle=secrets.token_hex(16)
            self.free.remove(r.slot)
            self.prefixes[handle]=(r.slot,r.prompt)
            handles.append(handle)
        return handles

    def release_prefix(self,handle):
        slot,_=self.prefixes[handle]
        if slot in self.active or any(r.prefix==handle for r in self.pending):
            raise RuntimeError("prefix has an outstanding turn")
        del self.prefixes[handle]
        self.free.add(slot)

    def submit(self,prompt,budget,seed=None,stops=(),prefix=None):
        p=self._ids(prompt)
        if type(budget) is not int or budget<1 or len(p)+budget>self.context:
            raise ValueError("invalid reply budget")
        if seed is not None and (type(seed) is not int or not 0<=seed<2**64):
            raise ValueError("invalid seed")
        stopset=frozenset(stops)
        if any(type(t) is not int or not 0<=t<len(self.m.head) for t in stopset):
            raise ValueError("invalid stop ID")
        if prefix is not None:
            _,old=self.prefixes[prefix]
            if p[:len(old)]!=old or len(p)<=len(old):raise ValueError("prefix mismatch or empty suffix")
            self.queries+=1
        elif not self.free and len(self.prefixes)==len(self.cache[0][0]):
            raise BufferError("all slots reserved by resident prefixes")
        r=Request(p,budget,seed,stopset,prefix)
        self.pending.append(r)
        return r

    def _ordinary_slot(self,r):
        slot=min(self.free)
        if self.automatic:
            self.queries+=1
            best=0
            for candidate in sorted(self.free):
                prev=self.history.get(candidate,())
                # Leave the final prompt token to compute its head, as in block caching.
                length=min(len(r.prompt)-1,len(prev))
                matched=0
                for offset in range(0,length-15,16):
                    if prev[offset:offset+16]!=r.prompt[offset:offset+16]:break
                    matched+=16
                if matched>best:best,slot=matched,candidate
            if best:
                r.cursor=best
                self.hits+=1
                self.reused+=best
            self.history.pop(slot,None)
        self.free.remove(slot)
        return slot

    def _admit(self):
        waiting=[]
        for r in self.pending:
            if r.prefix is not None:
                slot,p=self.prefixes[r.prefix]
                if slot in self.active:
                    waiting.append(r)
                    continue
                r.cursor=len(p)
                self.hits+=1
                self.reused+=r.cursor
            elif self.free:
                slot=self._ordinary_slot(r)
            else:
                waiting.append(r)
                continue
            r.slot=slot
            self.active[slot]=r
        self.pending=waiting

    def abort_active(self):
        # A failed tick may have overwritten some ordinary records. Never publish
        # those rows as reusable history. Explicit prefix bytes precede all writes.
        for slot,r in self.active.items():
            self.history.pop(slot,None)
            if r.prefix is None:self.free.add(slot)
        self.active.clear()
        self.pending.clear()

    @staticmethod
    def _runs(jobs,key):
        jobs=sorted(jobs,key=lambda r:r.slot)
        for _,seq in groupby(enumerate(jobs),lambda pair:(pair[1].slot-pair[0],key(pair[1]))):
            yield [r for _,r in seq]

    def _emit(self,jobs,a,wide=False):
        do_sample=any(r.seed is not None for r in jobs)
        ids,words=self.m.choose(a,wide=wide,with_words=do_sample)
        # The order-284 selector accepts one absolute position per invocation.
        # Group its rows by next position while retaining original slot order.
        by_position={}
        for i,r in enumerate(jobs):
            if r.seed is not None:by_position.setdefault(r.cursor,[]).append(i)
        for pos,indices in by_position.items():
            ix=torch.tensor(indices,device="cuda")
            seeds=torch.from_numpy(np.array([jobs[i].seed for i in indices],dtype="<u8").view("<i8")).cuda()
            sums=torch.empty((len(ix),TILES),device="cuda",dtype=torch.int64)
            ids[ix]=self.law(ids[ix],words[ix],seeds,torch.tensor([pos],device="cuda",dtype=torch.int32),0,sums)
        for r,t in zip(jobs,ids.tolist()):
            r.output.append(t)
            if t in r.stops:r.reason="stop"
            elif len(r.output)==r.budget:r.reason="length"
            if r.reason:
                del self.active[r.slot]
                if r.prefix is None:
                    if self.automatic:self.history[r.slot]=r.prompt
                    self.free.add(r.slot)

    @torch.inference_mode()
    def tick(self):
        self._admit()
        def work(r):
            if r.output:return ("decode",1,True)
            if r.cursor==0:return ("wide",1,len(r.prompt)==1)
            width=min(self.chunk,len(r.prompt)-r.cursor)
            return ("prefill",width,r.cursor+width==len(r.prompt))
        # Snapshot groups because emission retires slots.
        for group in self._runs(list(self.active.values()),work):
            phase,width,emit=work(group[0])
            if phase=="wide":a=self._wide(group)
            else:
                ids=[[r.output[-1]] if phase=="decode" else r.prompt[r.cursor:r.cursor+width] for r in group]
                a=self._step_rows(group,ids,[r.cursor for r in group])
            for r in group:r.cursor+=width
            if emit:self._emit(group,a,wide=(phase=="wide"))
        self.engine.read_audit()
