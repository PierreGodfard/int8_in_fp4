import triton
import triton.language as tl
@triton.jit
def _winner(BV,BI,O,NB:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);j=tl.arange(0,B)
    v=tl.load(BV+row*NB+j,j<NB,other=-(1<<62))
    i=tl.load(BI+row*NB+j,j<NB,other=2147483647)
    high=tl.max(v,0)
    tl.store(O+row,tl.min(tl.where(v==high,i,2147483647),0))

