"""The candidate HTTP adapter. Token generation, receipts and text serialization are synchronous."""
import hashlib
import json
import os
import struct
import tempfile
import time
from pathlib import Path

import numpy as np
from aiohttp import web

ROOT = Path(__file__).resolve().parent
BINDING = 'SHA256(kernel32 || manifest32 || P:u32le || prompt:i32le[P] || O:u32le || reply:i32le[O])'


def receipt(prompt, reply, kernel, manifest):
    h = hashlib.sha256(bytes.fromhex(kernel) + bytes.fromhex(manifest))
    for ids in (prompt, reply):
        h.update(struct.pack('<I', len(ids)))
        h.update(memoryview(np.ascontiguousarray(ids, dtype='<i4')))
    return h.hexdigest()


def prompt_array(body,p,o,cap):
    if not isinstance(body,dict) or not isinstance(body.get('model'),str):
        raise ValueError('expected a completion request')
    if (type(body.get('max_tokens')) is not int or body['max_tokens'] != o
            or type(body.get('temperature')) not in (int,float) or body['temperature'] not in (0,1)
            or body.get('ignore_eos') is not True or body.get('stream') is not False):
        raise ValueError('workload requires greedy or temperature one, fixed length, non-streaming generation')
    rows = body.get('prompt')
    if not isinstance(rows,list) or not 1 <= len(rows) <= cap:
        raise ValueError('batch size outside declared capacity')
    for row in rows:
        if not isinstance(row,list) or len(row)!=p or any(type(i) is not int or not 0<=i<128256 for i in row):
            raise ValueError('expected rectangular prompt ids for this workload')
    return np.asarray(rows,dtype='<i4')


def replace(path,writer,mode):
    with tempfile.NamedTemporaryFile(mode=mode,dir=path.parent,delete=False) as out:
        tmp = Path(out.name)
        try:
            writer(out)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


class Service:
    def __init__(self, engine, tokenizer, config, workload):
        self.engine = engine
        self.tokenizer = tokenizer
        self.config = config
        self.p,self.o = config['workloads'][workload]
        self.cap = config['max_level'][workload]
        self.pending = []
        self.next_k = 0

    async def complete(self,request):
        start = time.perf_counter()
        try:
            body = await request.json()
            prompts = prompt_array(body,self.p,self.o,self.cap)
        except (ValueError,TypeError) as err:
            raise web.HTTPBadRequest(text=str(err)) from err
        from law_a import request_seeds
        seeds = None
        if body['temperature']==1:
            seeds = body.get('st_seeds')
            if seeds is None:
                seeds = request_seeds(prompts)
            if not isinstance(seeds,list) or len(seeds)!=len(prompts) or any(type(x) is not int or not 0<=x<2**64 for x in seeds):
                raise web.HTTPBadRequest(text="expected one uint64 per prompt")
        ids = self.engine.generate(prompts,seeds)
        if (ids.shape != (len(prompts),self.o) or ids.dtype != np.dtype('<i4') or
                ids.min()<0 or ids.max()>=128256):
            raise RuntimeError('invalid generated token buffer')
        st = self.engine.stats
        kernels = [st['kernel_digest']]*len(prompts) if seeds is None else [
            hashlib.sha256(b'order302/law-A/v1\0'+bytes.fromhex(st['kernel_digest'])+struct.pack('<Q',seed)).hexdigest()
            for seed in seeds]
        hashes = [receipt(p,r,k,st['manifest_digest']) for p,r,k in zip(prompts,ids,kernels)]
        texts = self.tokenizer.batch_decode(ids.tolist(),skip_special_tokens=True)
        choices = [dict(index=i,text=s,finish_reason='length',logprobs=None)
                   for i,s in enumerate(texts)]
        usage = dict(prompt_tokens=prompts.size,completion_tokens=ids.size,total_tokens=prompts.size+ids.size)
        response = web.json_response(dict(id=f'cmpl-{self.next_k}',object='text_completion',
            created=int(time.time()),model=body['model'],choices=choices,usage=usage,st_receipts=hashes),
            dumps=lambda x: json.dumps(x,ensure_ascii=False,separators=(',',':')))
        elapsed = time.perf_counter()-start
        phases = self.engine.phases
        record = dict(k=self.next_k,bindings=hashes,server_seconds=elapsed,**phases)
        self.pending.append((ids,record))
        self.next_k += 1
        return response

    async def info(self,request):
        return web.json_response(dict(kernel_spec=['SERVING-SPEC.md'], capacity=self.config['capacity'],
            levels=self.config['levels'], max_level=self.config['max_level'],
            phases=self.engine.phases, audit=self.engine.audit,
            server_s=self.pending[-1][1]["server_seconds"] if self.pending else None, prefix_cache_queries=0, prefix_cache_hits=0,
            prefix_cache_enabled=False, binding=BINDING, served_batches=self.next_k, **self.engine.stats))

    async def dump(self,request):
        body = await request.json()
        if not isinstance(body,dict) or not isinstance(body.get('dir'),str) or not body['dir']:
            raise web.HTTPBadRequest(text='expected output directory')
        directory = Path(body['dir'])
        directory.mkdir(parents=True,exist_ok=True)
        batch_ids = []
        if self.pending:
            bind = directory/'bind.jsonl'
            # Commit the index only once all .npy files exist. A failed write is
            # retryable because pending remains intact and the index replaces atomically.
            existing = bind.read_bytes() if bind.exists() else b''
            index = {x['k']:x for x in map(json.loads,existing.splitlines())}
            additions = []
            for ids,record in self.pending:
                k = record['k']
                if k in index and index[k] != record:
                    raise web.HTTPConflict(text=f'batch {k} belongs to another record')
                replace(directory/f'ids-{k}.npy',lambda f: np.save(f,ids,allow_pickle=False),'wb')
                replace(directory/f'receipts-{k}.json',lambda f: json.dump(record['bindings'],f),'w')
                if k not in index:
                    additions.append(json.dumps(record,separators=(',',':')).encode()+b'\n')
                batch_ids.append(k)
            replace(bind,lambda f: f.writelines([existing,*additions]),'wb')
            self.pending.clear()
        return web.json_response(batch_ids)

    def app(self):
        app = web.Application(client_max_size=128*1024**2)
        async def health(_):
            return web.json_response({'status':'ok'})
        app.router.add_get('/health',health)
        app.router.add_post('/v1/completions',self.complete)
        app.router.add_get('/st/info',self.info)
        app.router.add_post('/st/dump',self.dump)
        return app


def main():
    import sys
    import torch
    from setup_model import tokenizer
    from engine import Engine
    port,workload = sys.argv[1:]
    cfg = json.loads((ROOT/'config.json').read_text())
    if 'SHAPE302' in os.environ:
        cfg['workloads'][workload]=list(map(int,os.environ['SHAPE302'].split(',')))
        cfg['max_level'][workload]=int(os.environ['CAP302'])
        p_new,o_new=cfg['workloads'][workload]
        cfg['capacity']={f'{p_new}x{o_new}':cfg['max_level'][workload]}
        cfg['levels']={workload:[cfg['max_level'][workload]]}
    p,o = cfg['workloads'][workload]
    start = time.perf_counter()
    tok = tokenizer()
    with torch.inference_mode():
        engine = Engine(p,o,cfg)
    engine.stats['setup_gpu_seconds'] = time.perf_counter()-start
    print(json.dumps(engine.stats),flush=True)
    service = Service(engine,tok,cfg,workload)
    web.run_app(service.app(),host='127.0.0.1',port=int(port),access_log=None,print=None)


if __name__ == '__main__':
    main()
