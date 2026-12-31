import time
"""Single-GPU incremental HTTP driver for cached turns and open-loop arrivals."""
import asyncio,hashlib,json,os,struct
from pathlib import Path
import numpy as np
import torch
from aiohttp import web
from engine import Engine
from law_a import request_seeds
from service import receipt
from setup_model import tokenizer
from stream302 import StreamEngine
from cached501 import eligible,run_closed
ROOT=Path(__file__).resolve().parent

class Service:
    def __init__(self,model,slots,cap):
        self.engine=StreamEngine(model,slots,cap,automatic=os.environ.get("AUTO_PREFIX302")=="1")
        self.tok=tokenizer()
        self.waiters={}
        self.worker=None
        self.kernel=model.stats["kernel_digest"]
        self.manifest=model.stats["manifest_digest"]

    async def run(self):
        try:
            while self.waiters:
                self.engine.tick()
                self.ticks501+=1
                if self.first501 is None and next(iter(self.waiters.values()))[0].output:
                    self.first501=time.perf_counter()
                for k,(req,future) in list(self.waiters.items()):
                    if req.reason:
                        if not future.done():future.set_result(req)
                        del self.waiters[k]
                await asyncio.sleep(0)
        except Exception as exc:
            self.engine.abort_active()
            for req,f in self.waiters.values():
                if not f.done():f.set_exception(exc)
            self.waiters.clear()
            raise
        finally:self.worker=None

    async def prime(self,request):
        body=await request.json()
        try:
            handles=self.engine.prepare_many(body["prompt"])
        except (KeyError,ValueError,BufferError) as exc:raise web.HTTPBadRequest(text=str(exc))
        return web.json_response(dict(handles=handles))

    async def release(self,request):
        for key in (await request.json())["handles"]:self.engine.release_prefix(key)
        return web.json_response(dict(ok=True))

    async def complete(self,request):
        entry=time.perf_counter()
        self.first501=None
        response=await self.measured_complete(request)
        self.server501=time.perf_counter()-entry
        return response

    async def measured_complete(self,request):
        body=await request.json()
        rows=body["prompt"]
        if rows and isinstance(rows[0],int):rows=[rows]
        if not rows or body.get("stream",False):raise web.HTTPBadRequest(text="expected token IDs")
        o=body["max_tokens"]
        seeds=body.get("st_seeds")
        if body.get("temperature",1)==0:seeds=[None]*len(rows)
        elif seeds is None:seeds=[body.get("seed",302)]*len(rows)
        handles=body.get("st_prefix_handles",[None]*len(rows))
        if len(seeds)!=len(rows) or len(handles)!=len(rows):raise web.HTTPBadRequest(text="row metadata mismatch")
        stops=() if body.get("ignore_eos",False) else (128001,128008,128009)
        jobs=[]
        self.ticks501=0
        try:
            for ids,seed,key in zip(rows,seeds,handles):
                jobs.append(self.engine.submit(ids,o,seed,stops,key))
        except (ValueError,KeyError,BufferError) as exc:
            rejected={id(r) for r in jobs}
            self.engine.pending=[r for r in self.engine.pending if id(r) not in rejected]
            raise web.HTTPBadRequest(text=str(exc))
        self.enter501=time.perf_counter()
        if os.environ.get("CLOSED501")=="1" and not self.waiters and eligible(self.engine,jobs):
            run_closed(self.engine,jobs)
        else:
            futures=[]
            for job in jobs:
                f=asyncio.get_running_loop().create_future()
                self.waiters[id(job)]=(job,f)
                futures.append(f)
            if self.worker is None:self.worker=asyncio.create_task(self.run())
            await asyncio.gather(*futures)
        leave=time.perf_counter()
        if self.ticks501:
            self.segment501=dict(clock="wall",prefill_s=self.first501-self.enter501,
                                 decode_s=leave-self.first501,ticks=self.ticks501)
        else:
            self.segment501=dict(clock="event",ticks=0,**self.engine.engine.phases)
        ids=[r.output for r in jobs]
        texts=self.tok.batch_decode(ids,skip_special_tokens=True)
        hashes=[]
        for r in jobs:
            k=self.kernel if r.seed is None else hashlib.sha256(b'order302/law-A/v1\0'+bytes.fromhex(self.kernel)+struct.pack('<Q',r.seed)).hexdigest()
            hashes.append(receipt(r.prompt,r.output,k,self.manifest))
        p=sum(map(len,rows))
        n=sum(map(len,ids))
        return web.json_response(dict(choices=[dict(index=i,text=t,finish_reason=r.reason) for i,(r,t) in enumerate(zip(jobs,texts))],
                usage=dict(prompt_tokens=p,completion_tokens=n,total_tokens=p+n),st_receipts=hashes))

    async def info(self,r):
        return web.json_response(dict(closed501=getattr(self.engine,"closed501",0),queries=self.engine.queries,
            server_s=getattr(self,"server501",None),cached=getattr(self,"segment501",{}),
            audit=self.engine.engine.audit, **self.engine.engine.stats,hits=self.engine.hits,reused=self.engine.reused,unresolved=self.engine.engine.audit["unresolved"]))

    def app(self):
        app=web.Application(client_max_size=128*1024**2)
        app.router.add_post("/v1/completions",self.complete)
        app.router.add_post("/st/prime",self.prime)
        app.router.add_post("/st/release",self.release)
        app.router.add_get("/st/info",self.info)
        app.router.add_get("/health",self.info)
        return app

if __name__=="__main__":
    with torch.inference_mode():
        engine=Engine(1,1,json.loads((ROOT/"config.json").read_text()))
        svc=Service(engine,int(os.environ["SLOTS302"]),int(os.environ["CONTEXT302"]))
        web.run_app(svc.app(),host="127.0.0.1",port=int(os.environ.get("PORT302","8302")),access_log=None,print=None)
