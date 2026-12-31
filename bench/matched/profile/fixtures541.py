"""Reconstruct the registered P2, P3 and P4 batches on the rental. No token IDs in expected.json."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
BENCH = None
STREAM = None
CORPUS = '1b912bb2783903d18f69407294dc3e6aafbffa9b99553c7285c6dfc05a869f17'
KERNEL = 'f0ff87de2faad798a1f970e4514fc46e8a0c644d3c2cea52489fdd7661d81784'
MANIFEST = '2d54cffb707d13960b41391b4e720f222d525ec98be8236839765f03ae0f8145'
TRIAL = 'dev-498-v1'
TASKS = {'P2':(15872,512,0), 'P4':(15900,250,1), 'P3':(1000,4000,1)}
VISITS = [('warm',0),('timed',0),('timed',1),('timed',2)]
B = 8
PINS = {
    'client.py':'8f75aefd39e3e5c8b8dc0aae36dcd01c40e18e913210e004016aa64540b2bba0',
    'prompts.py':'1ab5e17f9050c8c9dff0717ac6bcd4370e0fddc00b7d06786b8e794d524288f4',
}
def require(ok,label):
    if not ok: raise ValueError('541 fixture check failed: '+label)

def digest(value):
    return hashlib.sha256(json.dumps(value,separators=(',',':')).encode()).hexdigest()

def draw_key(task,rep):
    return '|'.join(map(str,(TRIAL,task,TASKS[task][2],B,*VISITS[rep])))

def seeds_for(task,rep):
    def seed(i):
        return int.from_bytes(bytes.fromhex(digest([draw_key(task,rep),i]))[:8],'little')>>1
    return None if task=='P2' else [seed(i+1) for i in range(B)]

@lru_cache(maxsize=1)
def expected():
    return json.loads((HERE/'expected.json').read_text())

def _bench():
    for file,h in PINS.items():
        require(hashlib.sha256((BENCH/file).read_bytes()).hexdigest()==h,file)
    sys.path.insert(0,str(BENCH))
    import client
    require(Path(client.__file__).resolve()==BENCH/'client.py','bench client')
    return client

def _draw(task,corpus,client,records):
    p,o,mode=TASKS[task]
    prefixes=[[] for _ in range(B)]
    if task=='P4':
        prefixes,pw=corpus.draw(15000,B,TRIAL+'|P4|8|prime',distinct_head=set())
        heads=set()
    batches=[]
    for rep in range(4):
        key=draw_key(task,rep)
        if task=='P4':
            suffix,sw=corpus.draw(901,B,key,exclude_bos=True,distinct_head=heads)
            windows=[pw,sw]
            prompts=[a+b for a,b in zip(prefixes,suffix,strict=True)]
        else:
            prompts,windows=corpus.draw(p,B,key)
        seeds=seeds_for(task,rep)
        rec=records[rep]
        require(digest(windows)==rec['windows'],'window selection')
        body=client.completion(prompts,o,mode,client.seed(key))
        require(digest(body)==rec['input_sha256'],'HTTP body')
        if mode: body['st_seeds']=seeds
        require(digest(body)==rec['canonical_request_sha256'] and digest(seeds)==rec['seed_sha256'],'canonical request')
        batches.append((prefixes,prompts,seeds))
    return batches

@lru_cache(maxsize=3)
def _batches(task):
    client=_bench()
    corpus=client.Corpus(BENCH,STREAM,TRIAL)
    require(Path(sys.modules['prompts'].__file__).resolve()==BENCH/'prompts.py','prompt loader')
    require(corpus.metadata['sha256']==CORPUS,'stream')
    return _draw(task,corpus,client,expected()[task])

def fixture(task,rep):
    require(task in TASKS and type(rep) is int and 0<=rep<4,'fixture index')
    return _batches(task)[rep]

def receipt_digest(prompts,seeds,outputs):
    hashes=[]
    for i,(prompt,reply) in enumerate(zip(prompts,outputs,strict=True)):
        key=bytes.fromhex(KERNEL)
        if seeds is not None:
            key=hashlib.sha256(b'order302/law-A/v1\0'+key+struct.pack('<Q',seeds[i])).digest()
        h=hashlib.sha256(key+bytes.fromhex(MANIFEST))
        for ids in (prompt,reply):
            h.update(struct.pack('<I',len(ids)))
            h.update(struct.pack(f'<{len(ids)}i',*ids))
        hashes.append(h.hexdigest())
    return digest(hashes)

def check(task,rep,prompts,seeds,y,clips,priming=None):
    """Compare a direct call with both archived services. P4 warm-up includes priming once."""
    p,o,_=TASKS[task]
    require(type(rep) is int and 0<=rep<4,'repetition')
    target=expected()[task][rep]
    require(digest(seeds)==target['seed_sha256'],'seed')
    require(len(prompts)==len(y)==B and all(len(row)==p for row in prompts)
            and all(len(row)==o for row in y),'output dimensions')
    result=receipt_digest(prompts,seeds,y)
    require(result==target['receipts_sha256'],f'{task}/{rep} token receipt')
    counts=dict(clips)
    if task=='P4' and rep==0 and priming is not None:
        require(set(counts)==set(priming),'prefix counter fields')
        counts={k:v+priming[k] for k,v in counts.items()}
    require(counts==target['clips'],f'{task}/{rep} semantic counts')
    return result

