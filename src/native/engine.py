"""Closed-batch Format S serving. Fresh prompt and cache on each visit."""
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"kernel"))
from head201 import enable_lt
from format_s.model import MANIFEST, Model, SITES
from law_a import LawA, TILES


def bundle_dir():
    root=Path(os.environ["ST_MODEL_DIR"])
    for p in (root,root/"bundle-wide"):
        if (p/"manifest.json").is_file():
            return p
    raise FileNotFoundError("ST_MODEL_DIR must contain the enrolled Format S bundle")


class Engine:
    def __init__(self,p,o,config,bits=None):
        if not (p>=1 and o>=1 and p+o<=16384):
            raise ValueError("expected positive lengths and context at most 16384")
        self.p,self.o=p,o
        self.max_batch501=config["prefill_max_batch"]
        self.tokens501=config["prefill_token_budget"]
        self.prefill_batch=max(1,min(config["prefill_max_batch"],config["prefill_token_budget"]//p))
        if 'H100' in torch.cuda.get_device_name():
            enable_lt([json.loads(line) for line in (ROOT/"lt.jsonl").read_text().splitlines()])
            from head201 import load_shape_plans
            load_shape_plans(ROOT / "plans302.json")
        self.model=Model(bundle_dir(),bits if bits is not None else config["key_bits"])
        self.stream=torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        self.capacity=max(1,p+o-2)
        self.c=0
        self.graph=self.cache=self.tok=self.noise=None
        self.audit={}
        self.phases={}
        self.read_audit()
        self.stats=dict(kernel_digest=hashlib.sha256((ROOT/"SERVING-SPEC.md").read_bytes()).hexdigest(),
                        manifest_digest=MANIFEST,setup_bytes=torch.cuda.memory_allocated(),
                        gpu=torch.cuda.get_device_name(),key_bits=self.model.bits)
        self.graph_seeded=None
        self.law=LawA()
        self.law.table.record_stream(self.stream)
        self.stream.wait_stream(torch.cuda.current_stream())

    def read_audit(self):
        counts=self.model.counters.cpu().numpy()
        self.audit={name+"_clipped":int(row[:256].sum()) for name,row in zip(SITES,counts)}
        self.audit["unresolved"]=int(counts[:,256].sum())
        if self.audit["unresolved"]:
            raise ArithmeticError(f"Format S inference invariant failed: {self.audit}")

    def shape(self,batch,seeded):
        if batch==self.c and self.graph_seeded==seeded:
            return
        self.graph=self.cache=self.tok=self.noise=None
        self.c=0
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        self.cache=self.resident501 if hasattr(self,"resident501") else self.model.cache(batch,self.capacity)
        self.pos=torch.empty(batch,device="cuda",dtype=torch.int32)
        self.req=torch.arange(batch,device="cuda",dtype=torch.int32)
        self.tok=torch.empty(batch,device="cuda",dtype=torch.int64)
        self.seeds=torch.empty(batch,device="cuda",dtype=torch.int64) if seeded else None
        self.sums=torch.empty((batch,TILES),device="cuda",dtype=torch.int64) if seeded else None
        self.c=batch
        self.graph_seeded=seeded

    def wide(self,ids):
        m=self.model
        r=m.embedding[ids[:,0]]
        a=m.wide_norm(r,6)
        for l,cache in zip(m.layers,self.cache):
            r,a=m.wide_layer(l,r,a,cache)
        return a

    def choose(self,a,lo,hi,wide=False,prefill=False):
        if self.seeds is None:
            return self.model.choose(a,wide=wide)[0]
        ids, words = self.model.choose(a,wide=wide,with_words=True)
        return self.law(ids,words,self.seeds[lo:hi],self.pos,0 if prefill else 1,self.sums[lo:hi])

    def prefill(self,ids):
        m=self.model
        az=self.wide(ids)
        if self.p==1:
            self.tok.copy_(self.choose(az,0,self.c,wide=True,prefill=True))
            return
        self.prefill_span(ids[:,1:], 1)

    def prefill_span(self,ids,first):
        # Ordinary suffix on a populated cache. Only the last query produces a reply.
        block=max(1,min(2048,8192//self.prefill_batch))
        # Preserve frozen W1 tiling and graph for short prompts.
        if first==1 and self.p<=1024:
            block=self.p
        for start in range(0,ids.shape[1],block):
            part=ids[:,start:start+block]
            self.prefill_chunk(part,first+start,start+len(part[0])==ids.shape[1])

    def prefill_chunk(self,ids,first,last):
        m=self.model
        width=ids.shape[1]
        group=self.prefill_batch if self.p<=1024 else min(16,max(1,8192//width))
        for lo in range(0,self.c,group):
            hi=min(self.c,lo+group)
            n=hi-lo
            r=m.embedding[ids[lo:hi].reshape(-1)]
            r,a=m.norm(r,6)
            pos=torch.arange(first,first+width,device="cuda",dtype=torch.int32).repeat(n)
            req=torch.arange(n,device="cuda",dtype=torch.int32).repeat_interleave(width)
            for l,cache in zip(m.layers,self.cache):
                r,a=m.layer(l,r,a,tuple(v[lo:hi] for v in cache),pos,req,width+1,first=first)
            if not last: continue
            a=a.view(n,width,-1)[:,-1].contiguous()
            self.tok[lo:hi].copy_(self.choose(a,lo,hi,prefill=True))

    def decode(self):
        m=self.model
        r,a=m.norm(m.embedding[self.tok],6)
        for l,cache in zip(m.layers,self.cache):
            r,a=m.layer(l,r,a,cache,self.pos,self.req)
        self.tok.copy_(self.choose(a,0,self.c))
        self.pos.add_(1)

    @torch.inference_mode()
    def generate(self,prompts,seeds=None,*,prefix501=0):
        prompts=np.asarray(prompts)
        if prompts.ndim!=2 or prompts.shape[1]!=self.p or not len(prompts) or prompts.dtype.kind not in "iu" or np.any(prompts<0) or np.any(prompts>=len(self.model.head)):
            raise ValueError("invalid prompt IDs")
        if seeds is not None and (len(seeds)!=len(prompts) or any(type(s) is not int or not 0<=s<1<<64 for s in seeds)):
            raise ValueError("expected a uint64 seed for each prompt")
        with torch.cuda.stream(self.stream):
            self.shape(len(prompts),seeds is not None)
            ids=torch.as_tensor(prompts,device="cuda",dtype=torch.int64)
            output=torch.empty((self.o,self.c),dtype=torch.int32,device="cuda")
            start,mid,end=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            start.record()
            if seeds is not None:
                self.seeds.copy_(torch.from_numpy(np.asarray(seeds,dtype="<u8").view("<i8")))
            self.pos.fill_(self.p)
            if prefix501:
                self.prefill_span(ids[:,prefix501:],prefix501)
            else:
                self.prefill(ids)
            output[0].copy_(self.tok)
            self.pos.fill_(self.p)
            if self.o>1 and self.graph is None:
                audit=self.model.counters.clone()
                variants={self.p<self.model.short_limit,(self.p+self.o-2)<self.model.short_limit}
                self.graph={}
                for early in sorted(variants,reverse=True):
                    self.model.early=early
                    self.pos.fill_(self.p)
                    self.tok.copy_(output[0])
                    self.decode()
                    self.stream.synchronize()
                    self.pos.fill_(self.p)
                    self.tok.copy_(output[0])
                    graph=torch.cuda.CUDAGraph()
                    # Separate graphs specialize the PV tile; the actual causal
                    # length and the direct-write offset are always device words.
                    with torch.cuda.graph(graph,stream=self.stream,pool=next(iter(self.graph.values())).pool() if self.graph else None):
                        self.decode()
                    self.graph[early]=graph
                self.model.counters.copy_(audit)
                self.pos.fill_(self.p)
                self.tok.copy_(output[0])
            mid.record()
            for i in range(1,self.o):
                self.graph[self.p+i-1<self.model.short_limit].replay()
                output[i].copy_(self.tok)
            end.record()
            result=output.T.contiguous().cpu().numpy()
            self.read_audit()
            self.phases=dict(prefill_s=start.elapsed_time(mid)/1000,decode_s=mid.elapsed_time(end)/1000,
                             device_peak_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.memory_reserved())
            return result
