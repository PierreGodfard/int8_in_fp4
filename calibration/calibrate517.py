"""Same-device 508 synthetic plan search, fixed-plan holdout and exact replay gates."""
from functools import lru_cache, partial
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE),str(HERE/"aggressive")]
import protocol508 as proto
from protocol508 import check, compact, sha

context = {}


def emit(event,**fields):
    row = compact(dict(event=event,utc=time.strftime("%FT%TZ",time.gmtime()),**fields))
    with (folder/"raw.jsonl").open("a") as f:
        print(row,file=f)
    if event in ("build","complete","failed"):
        print(row,flush=True)
    if event=="search":
        sel = fields["selected"]
        print("selected",fields["shape"],sel["mode"],sel["candidate"],flush=True)


def tensor_sha(t):
    return hashlib.sha256(t.cpu().contiguous().numpy()).hexdigest()


def equal(a,b,label):
    check(a.shape==b.shape and a.dtype==b.dtype,(label,a.shape,b.shape,a.dtype,b.dtype))
    if not torch.equal(a,b):
        i = int((a!=b).flatten().to(torch.int32).argmax().item())
        raise ValueError((label,a.shape,i,a.flatten()[i].item(),b.flatten()[i].item()))


def sliced(t,corners):
    return t[[0,-1]] if corners else t


def logical(mode,p):
    return [p[i,j] for i in range(3) for j in range(3)] if mode=="reuse" else [p[0],p[1]]


@lru_cache(None)
def oracle_lut():
    p = base.digits.planes()
    return torch.tensor([p[i] for i in range(-128,128)],device="cuda",dtype=torch.float64)


def partial_check(mode,x,w,parts,out,corners):
    a = oracle_lut()[sliced(x,corners).long()+128]
    b = oracle_lut()[sliced(w,corners).long()+128]
    def product(i,j):
        return a[:,:,i].contiguous() @ b[:,:,j].contiguous().T
    if mode=="reuse":
        ref = [product(i,j) for i in range(3) for j in range(3)]
    else:
        ref = [sum(v*product(3*h+i,3*h+i) for i,v in enumerate(coeff))
               for h,coeff in enumerate(base.digits.WEIGHTS)]
    def sample(t):
        return t[[0,-1]][:,[0,-1]] if corners else t
    matrices = [sample(t) for t in logical(mode,parts)]
    for idx,(actual,expected) in enumerate(zip(matrices,ref,strict=True)):
        equal(actual,expected.float(),("partial",idx))
    if corners:
        return [v.to(torch.int32).tolist() for v in matrices+[sample(out)]]
    return [tensor_sha(v.to(torch.int32)) for v in matrices]


def asymmetric(m,k,n):
    def make(rows,cr,ct,crt,offset):
        r = torch.arange(rows,device="cuda",dtype=torch.int32)[:,None]
        t = torch.arange(k,device="cuda",dtype=torch.int32)
        values = ((cr*r+ct*t+crt*r*t+offset)%256-128).to(torch.int8)
        # Exercise an odd unaligned starting address even for multiples of four.
        raw = torch.empty(rows*k+1,device="cuda",dtype=torch.int8)
        result = raw[1:].view(rows,k)
        return result.copy_(values)
    return make(m,47,73,3,11),make(n,29,19,5,101)


def fixtures():
    pairs = torch.zeros((256,128),device="cuda",dtype=torch.int8)
    pairs[:,0] = torch.arange(-128,128,device="cuda",dtype=torch.int32)
    yield "pairs",pairs,pairs
    yield "asymmetric",*asymmetric(7,128,64)
    yield "tail",*asymmetric(33,1057,37)
    for k in (128,4096,14336):
        x,w = old.inputs(17,k,64)
        for i,v in enumerate((-128,127,126,0,1,-1)):
            x[i].fill_(v)
            w[i].fill_(v)
        x[1,0] = 126
        x[6,::2] = 127
        x[6,1::2] = -127
        w[6].fill_(127)
        for i,v,pos in ((7,115,-1),(8,-115,-1),(9,115,0)):
            for a in (x,w):
                a[i].fill_(v)
                a[i,pos] = 1 if v>0 else -1
        yield "rails",x,w


@lru_cache(None)
def scale_digest(mode,rows,k,side):
    raw = fast._uniform(rows,k) if mode=="reuse" else base.scales(rows,k,side)
    factors = [(2,)] if mode=="reuse" else (((2,4,8),(2,4,8)) if side==0 else ((2,14,28),(2,4,28)))
    h = hashlib.sha256()
    for block in factors:
        for r in range(0,rows,128):
            valid = min(128,rows-r)//32
            for scale in block:
                code = {2:64,4:72,8:80,14:86,28:94}[scale]
                tile = (bytes([code])*(valid*4)+bytes(16-valid*4))*32
                h.update(tile*(k//64))
    check(tensor_sha(raw)==h.hexdigest(),("scale bytes",mode,rows,k,side))
    return h.hexdigest()


def scales(mode,shape):
    mp,kp,np = proto.geometry(mode,*shape)
    return [scale_digest(mode,mp,kp,0),scale_digest(mode,np,kp,1)]


def pointers(pack):
    p = pack[0]
    view = fast.first_half(pack)
    ptr = [p.untyped_storage().data_ptr(),p.data_ptr(),view.data_ptr()]
    check(ptr[0]>0 and len(set(ptr))==1 and view.is_contiguous() and view.storage_offset()==0
          and view.numel()*2==p.numel() and view.stride()==(p.shape[-1]//3,1),"weight view")
    return ptr


def gates():
    for name,x,w in fixtures():
        shape = (x.size(0),x.size(1),w.size(0))
        packed = fast.pack(w)
        equal(packed[0],base.pack(w,1)[0],"weight pack")
        ref = old.oracle(x,w)
        for mode in ("reuse","six"):
            context.update(stage="gate",name=name,shape=shape,mode=mode)
            plans = fast.candidates(mode,shape)[0]
            out,parts = fast.plane_mm(x,packed,mode=mode,return_partial=True)
            equal(out,ref,"full fixture output")
            digests = partial_check(mode,x,w,parts,out,False)
            emit("gate",mode=mode,name=name,shape=shape,plans=plans,sha=tensor_sha(out),
                 partials=digests,ptr=pointers(packed),scale_sha=scales(mode,shape),
                 packed_sha=tensor_sha(packed[0]),checked=out.numel()*(1+len(digests)))


def weight_ring(first,count):
    ring = [first]
    for _ in range(1,count):
        ring.append((first[0].clone(),*first[1:]) if isinstance(first,tuple) else first.clone())
    check(len({(p[0] if isinstance(p,tuple) else p).data_ptr() for p in ring})==count,"weight addresses")
    return ring


class Replay:
    def __init__(self,fn,x,ring,expose=False):
        self.ring = ring
        self.outputs = []
        self.parts = None
        self.graph = torch.cuda.CUDAGraph()
        # Warm all allocations, handles, descriptors and kernels on this stream.
        fn(x,ring[0])
        stream = torch.cuda.current_stream()
        stream.synchronize()
        self.graph.capture_begin()
        try:
            for i,w in enumerate(ring):
                if expose and i==0:
                    out,self.parts = fn(x,w,return_partial=True)
                else:
                    out = fn(x,w)
                self.outputs.append(out)
        finally:
            self.graph.capture_end()

    def check(self,ref):
        for idx,out in enumerate(self.outputs):
            equal(out,ref,("replay",idx))

    def close(self):
        # No outstanding device work may retain outputs or captured addresses.
        torch.cuda.current_stream().synchronize()
        self.parts = None
        self.outputs.clear()
        self.graph.reset()
        self.graph = None
        self.ring = None


def purge():
    # All local tensors from the previous phase have gone out of scope.
    # Private graph pools otherwise accumulate across large logical shapes.
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def time_replays(replays,warmups,blocks):
    count = len(replays[0].ring)
    check(all(len(r.ring)==count for r in replays),"mismatched address count")
    start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    for _ in range(warmups):
        for r in replays:
            r.graph.replay()
    torch.cuda.current_stream().synchronize()
    result = [[] for _ in replays]
    for i in range(blocks):
        for t in range(len(replays)):
            idx = (i+t)%len(replays)
            start.record()
            replays[idx].graph.replay()
            end.record()
            end.synchronize()
            us = start.elapsed_time(end)*1000/count
            check(0<us<1e9,("bad timing",us))
            result[idx].append(us)
    return result


def search(shape):
    m,k,n = shape
    seed = 504000+13*m+7*k+n+5080000
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x,w = (torch.randint(-128,128,(r,k),device="cuda",dtype=torch.int8,generator=generator) for r in (m,n))
    ref = old.oracle(x,w)
    ring = weight_ring(fast.pack(w),proto.copies(*shape))
    rows,graphs = [],[]
    for mode in (("reuse","six") if m<=96 else ("six",)):
        for idx,plans in enumerate(fast.candidates(mode,shape)):
            row = dict(mode=mode,candidate=idx,plans=plans)
            context.update(stage="capture",shape=shape,**row)
            fn = partial(fast.plane_mm,mode=mode,candidate=idx)
            graphs.append(Replay(fn,x,ring))
            rows.append(row)
    context.update(stage="search",candidates=rows)
    samples = time_replays(graphs,2,5)
    for graph,row,us in zip(graphs,rows,samples,strict=True):
        row["us"] = us
        context.update(stage="calibration comparison",**row)
        graph.check(ref)
        graph.close()
    best = proto.select(rows)
    emit("search",shape=shape,copies=len(ring),seed=seed,candidates=rows,selected=best)
    return dict(shape=shape,**best)


def write_rail(t,fill,unit):
    t.fill_(fill)
    t[:,-1].fill_(unit)
    t[1::2].neg_()


def rails(row,x,w,replay):
    mode,shape = row["mode"],row["shape"]
    m,k,n = shape
    first = replay.ring[0]
    ptr = pointers(first)
    matrices = logical(mode,replay.parts)+[replay.outputs[0]]
    for fill,unit in proto.RAILS[mode]:
        write_rail(x,fill,unit)
        write_rail(w,fill,unit)
        packed = fast.pack(w)[0]
        for buf in replay.ring:
            buf[0].copy_(packed)
        del packed
        for phase in (1,-1):
            context.update(stage="adversarial replay",fill=fill,unit=unit,phase=phase)
            if phase<0:
                x.neg_()
            replay.parts.fill_(float("nan"))
            for out in replay.outputs:
                out.fill_(-2147483648)
            replay.graph.replay()
            expected = proto.tiles(mode,m,k,fill,unit,phase)
            h = min(m,2)
            tiles = []
            for idx,(v,tile) in enumerate(zip(matrices,expected,strict=True)):
                tiny = torch.tensor(tile,device="cuda",dtype=v.dtype)
                full = tiny.repeat((m+h-1)//h,n//2)[:m,:]
                equal(v,full,("replay rail",idx))
                tiles.append(v[:h,:2].to(torch.int32).tolist())
                del full
            for extra in replay.outputs[1:]:
                equal(extra,matrices[-1],"rail clone")
            check(tiles==expected and pointers(first)==ptr,"readback or weight storage changed")
            emit("rail",mode=mode,shape=shape,candidate=row["candidate"],fill=fill,unit=unit,phase=phase,
                 ptr=ptr,tiles=tiles,sha=proto.digest(tiles),checked=len(matrices)*m*n,
                 extra_outputs_checked=(len(replay.outputs)-1)*m*n)


def holdout(row):
    shape,mode = row["shape"],row["mode"]
    m,k,n = shape
    context.clear()
    context.update(stage="holdout",**row)
    x,w = old.inputs(*shape)
    ref = old.oracle(x,w)
    count = proto.copies(*shape)
    ring = weight_ring(fast.pack(w),count)
    selected = Replay(partial(fast.plane_mm,mode=mode,restore=compact(row["plans"])),x,ring,True)
    us = {}
    selected.graph.replay()
    selected.check(ref)
    out = selected.outputs[0]
    corners = partial_check(mode,x,w,selected.parts,out,True)
    view = fast.first_half(ring[0])
    emit("holdout",**row,copies=count,seed=504000+13*m+7*k+n,ptr=pointers(ring[0]),
         stride=list(view.stride()),storage_offset=view.storage_offset(),scale_sha=scales(mode,shape),
         packed_bytes=ring[0][0].numel(),corners=corners,sha=proto.digest(corners),
         output_sha=tensor_sha(out),checked=m*n,us=us,restored=True)
    del ref
    rails(row,x,w,selected)
    del out
    selected.close()


def run():
    global torch,old,base,fast
    import torch
    import oracle517 as old
    import fp4504 as base
    import fast508 as fast
    check(__debug__,"assertions required")
    for mod in (old,base,base.digits,fast,proto):
        check(Path(mod.__file__).resolve()==HERE/(mod.__name__+".py"),mod)
    sources = {p:sha(HERE/p) for p in proto.RUNTIME+("served-shapes.json","oracle517.py","calibrate517.py")}
    # Public registry stores the expanded triples without the original lab metadata.
    shapes = list(map(tuple, json.loads((HERE/"served-shapes.json").read_text())))
    check(proto.digest(shapes)==proto.SHAPES_SHA, "shape order")
    identity,command = fast.build(folder)
    emit("build",sources=sources,identity=identity,command=command,
         compiler=subprocess.check_output(["nvcc","--version"],text=True),
         shapes=shapes,algebra=base.digits.test(),
         descriptor="TN CUDA_R_4F_E2M1 VEC16_UE4M3 C=D=CUDA_R_32F COMPUTE_32F",
         workspace=32<<20)
    rows = []
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        gates()
        purge()
        for shape in shapes:
            context.clear()
            context.update(stage="calibration",shape=shape)
            row = search(shape)
            purge()
            proto.validate_row(row,identity["libraries"]["cublaslt_versions"].values())
            holdout(row)
            purge()
            print("released",shape,torch.cuda.memory_allocated(),torch.cuda.memory_reserved(),flush=True)
            rows.append(row)
    stream.synchronize()
    check(fast.libraries()==identity["libraries"],"library drift")
    check(sha(folder/"fast508.so")==identity["fast_sha"],"binary drift")
    check(all(sha(HERE/p)==h for p,h in sources.items()),"source drift")
    manifest = folder/"plans.json"
    manifest.write_text(compact(dict(identity=identity,sources=sources,rows=rows))+"\n")
    digest = sha(manifest)
    emit("complete",shapes=len(rows),plans_sha=digest,
         peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
    (folder/"finished").write_text(digest+"\n")


if __name__=="__main__":
    folder = Path(sys.argv[1]).resolve()
    folder.mkdir()
    try:
        run()
    except Exception:
        emit("failed",context=context,error=traceback.format_exc())
        raise
