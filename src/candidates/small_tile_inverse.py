import math
from functools import lru_cache

import torch


@lru_cache(maxsize=24)
def contrast_basis(width,dtype,device):
    basis=torch.zeros(width,width-1,dtype=dtype,device=device)
    for k in range(1,width):
        scale=1/math.sqrt(k*(k+1))
        basis[:k,k-1]=scale
        basis[k,k-1]=-k*scale
    return basis


def small_tile_inverse(gram):
    size=gram.size(-1)
    if not 2<=size<=4:
        raise ValueError("The direct inverse handles tiles of width two through four.")
    basis=contrast_basis(size,gram.dtype,gram.device)
    reduced=basis.mT@gram@basis
    system=torch.eye(size-1,dtype=gram.dtype,device=gram.device)+reduced
    if size==2:
        density=system[...,0,0]
        inverse=system.reciprocal()
    elif size==3:
        row0,row1=system.unbind(-2)
        a,b=row0.unbind(-1)
        c,d=row1.unbind(-1)
        density=a*d-b*c
        inverse=torch.stack((d,-b,-c,a),-1).unflatten(-1,(2,2))/density[...,None,None]
    else:
        first,second,third=system.unbind(-2)
        a=torch.linalg.cross(second,third)
        b=torch.linalg.cross(third,first)
        c=torch.linalg.cross(first,second)
        density=(first*a).sum(-1)
        inverse=torch.stack((a,b,c),-1)/density[...,None,None]
    delta=-basis@(inverse@reduced)@basis.mT
    return delta,density.log()
