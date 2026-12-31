import torch
def oracle(x,w):
    # Each signed integer and every intermediate sum of products is exact in
    # binary64 even over full K. Dense cuBLAS double, independent of the arms.
    return (x.double() @ w.double().T).to(torch.int32)

def inputs(m,k,n):
    g=torch.Generator(device='cuda').manual_seed(504000+13*m+7*k+n)
    return tuple(torch.randint(-128,128,(r,k),device='cuda',dtype=torch.int8,generator=g) for r in (m,n))
