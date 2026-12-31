"""Actual FP4 tensor-core experiment. Run only on a rented Blackwell GPU."""
import ctypes as C
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess
import tempfile
import torch
import digits504 as digits

P,I=C.c_void_p,C.c_int
HERE=Path(__file__).resolve().parent


@lru_cache(None)
def setup():
    assert torch.cuda.get_device_capability() in ((10,0),(10,3))
    if torch.cuda.is_current_stream_capturing():raise RuntimeError('warm up first')
    src=HERE/'fp4504.cu'
    arch='sm_'+''.join(map(str,torch.cuda.get_device_capability()))
    out=Path(tempfile.gettempdir())/('awe-'+arch+'-'+hashlib.sha256(src.read_bytes()).hexdigest()[:20]+'.so')
    if not out.exists():
        with tempfile.TemporaryDirectory() as t:
            tmp=Path(t)/'awe.so'
            subprocess.run(['nvcc','-std=c++17','-O3','-arch='+arch,'-shared','-Xcompiler','-fPIC',
                            str(src),'-o',str(tmp),'-lcublasLt'],check=True)
            tmp.replace(out)
    lib=C.CDLL(str(out))
    lib.encode504.argtypes=[P,P,P,I,I,I,I,P]
    lib.gemm504.argtypes=[P]*7+[C.c_size_t]+[I]*5+[P]
    table=digits.planes()
    lut=torch.tensor([digits.encode(table[i if i<128 else i-256]) for i in range(256)],
                     dtype=torch.int32,device='cuda')
    return lib,lut,torch.empty((32<<20,),dtype=torch.uint8,device='cuda')


@lru_cache(None)
def scales(rows,k,side):
    # Physical tiles are 128 rows x 4 scales, with K tiles consecutive.
    # Every tile here is uniform. Boundaries align at multiples of 64 bytes of INT8.
    if torch.cuda.is_current_stream_capturing():raise RuntimeError('warm scales first')
    blocks=(rows+127)//128
    out=torch.empty((2,blocks,3,k//64,512),device='cuda',dtype=torch.uint8)
    for i,v in enumerate(digits.SCALES[side]):
        out[i//3,:,i%3].fill_(digits.scale_code(v))
    # 128x4 tile has physical dimensions [outer%32, outer//32, inner].
    # Rows are already padded to 32 by pack(). Zero unused rows of last tile.
    if rows%128:
        view=out.view(2,blocks,3,k//64,32,4,4)
        view[:,-1,:,:,:,(rows%128)//32:,:].zero_()
    return out


def pack(t,side):
    if t.dtype!=torch.int8 or not t.is_contiguous() or not t.is_cuda or t.ndim!=2:
        raise ValueError('contiguous signed INT8 CUDA matrix required')
    rows,k=t.shape
    if not (0<k<=digits.LIMIT and 0<rows<=131072):raise ValueError(t.shape)
    rp=(rows+31)//32*32
    kp=(k+63)//64*64
    lib,lut,_=setup()
    dest=torch.empty((2,rp,3*kp//2),device=t.device,dtype=torch.uint8)
    rc=lib.encode504(t.data_ptr(),dest.data_ptr(),lut.data_ptr(),rows,k,rp,kp,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('encode504',rc))
    return dest,scales(rp,kp,side),rows,k


def plane_mm(x,weight,*,return_partial=False):
    a,sx,m,k=pack(x,0)
    w,sw,n,kw=weight
    mp,np=a.shape[1],w.shape[1]
    assert k==kw and mp*np<2**31-256 and a.device==w.device
    lib,_,work=setup()
    tmp=torch.empty((2,mp,np),device=a.device,dtype=torch.float32)
    out=torch.empty((m,n),device=a.device,dtype=torch.int32)
    rc=lib.gemm504(*(t.data_ptr() for t in (a,w,sx,sw,tmp,out,work)),work.numel(),
                   m,n,mp,np,(k+63)//64*64,torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError(('gemm504',rc))
    if return_partial:return out,tmp[:,:m,:n]
    return out
