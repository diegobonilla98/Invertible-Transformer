import math

import torch
from torch import nn

from src.candidates.small_tile_inverse import small_tile_inverse
from src.candidates.tiled_resolvent import tile_schedule


class HeadwiseTiles(nn.Module):
    def __init__(self,address_width,value_width,heads=3,radix=4,static=False,analytic=False,spectral_budget=None,
                 signed_strength=False):
        super().__init__()
        if min(address_width,value_width,heads)<1 or value_width%heads or radix<2:
            raise ValueError("Use positive widths, equal head channels, and radix at least two.")
        self.heads = heads
        self.radix = radix
        self.static = static
        self.analytic = analytic
        if spectral_budget is not None and (not math.isfinite(spectral_budget) or not 0 < spectral_budget <= 10):
            raise ValueError("The per-block spectral budget must be positive and at most ten.")
        if signed_strength and spectral_budget is not None:
            raise ValueError("Signed strength uses trace normalization in place of a spectral budget.")
        self.spectral_budget = spectral_budget
        self.signed_strength = signed_strength
        self.query_key = nn.Linear(address_width,heads*8)
        self.strength = nn.Parameter(torch.full((heads,),0. if signed_strength else .2))
        self.base = nn.Parameter(torch.zeros(value_width))

    def attention_tiles(self,address):
        batch,length,_ = address.shape
        context = torch.zeros_like(address) if self.static else address
        q,k = self.query_key(context).reshape(batch,length,2,self.heads,4).unbind(2)
        schedule = tile_schedule(length,self.radix,address.device)
        for indices,valid,restore in schedule:
            query,key = q[:,indices].transpose(2,3).tanh(),k[:,indices].transpose(2,3).tanh()
            score = 2 * (query@key.mT)
            weight = score.masked_fill(~valid[None,:,None,None,:],-torch.inf).softmax(-1)
            yield indices,valid,restore,weight*valid[None,:,None,:,None]

    def plans(self,address):
        length = address.size(1)
        schedule = tile_schedule(length,self.radix,address.device)
        amplitude = 1 if self.spectral_budget is None else math.expm1(self.spectral_budget/(4*max(1,len(schedule))))/self.radix
        strength = .75*self.strength.tanh() if self.signed_strength else amplitude*self.strength.sigmoid()
        strength = strength[None,None,:,None,None]
        plans = []
        for indices,valid,restore,weight in self.attention_tiles(address):
            uniform = valid.to(address.dtype)/valid.sum(-1,keepdim=True)
            centered = weight-(uniform[:,None,:]*valid[:,:,None])[None,:,None]
            gram = centered.mT@centered
            if self.signed_strength:
                trace=gram.diagonal(dim1=-2,dim2=-1).sum(-1)
                gram=gram/(1+trace[...,None,None])
            eye = torch.eye(gram.size(-1),device=address.device,dtype=address.dtype)
            weighted = strength*gram
            system = eye+weighted
            if self.analytic and gram.size(-1)<=4:
                delta, logdet = small_tile_inverse(weighted)
                backward = eye+delta
            else:
                backward = torch.linalg.cholesky(system)
                logdet = None
            plans.append((indices,restore,system,backward,logdet))
        return plans

    def channels(self,x,transpose):
        width=x.size(-1)
        even=width-width%2
        if not transpose:
            x=x.roll(1,dims=-1)
        a,b=x[...,:even].unflatten(-1,(-1,2)).unbind(-1)
        sign=-1 if transpose else 1
        y=(torch.stack((a+sign*b,b-sign*a),-1)*2**-0.5).flatten(-2)
        y=torch.cat((y,x[...,even:]),-1)
        return y.roll(-1,dims=-1) if transpose else y

    def tiles(self,values,plan,inverse):
        ix,restore,system,backward,logdet=plan
        packed=values[:,ix].unflatten(-1,(self.heads,-1)).transpose(2,3)
        if inverse:
            result=system@packed
        elif logdet is None:
            result=torch.cholesky_solve(packed,backward)
        else:
            result=backward@packed
        return result.transpose(2,3).flatten(-2).flatten(1,2)[:,restore]

    def forward(self,address,value,inverse=False):
        sign=-1 if inverse else 1
        limit=0.7 if self.spectral_budget is None else self.spectral_budget/4
        logscale=sign*limit*self.base.tanh()
        scale=logscale.exp()
        plans=self.plans(address)
        value=value*scale
        for plan in plans:
            value=self.channels(self.tiles(value,plan,inverse),False)
        for plan in reversed(plans):
            value=self.tiles(self.channels(value,True),plan,inverse)
        total=2*address.size(1)*logscale.sum()+value.new_zeros(len(value))
        multiplicity=value.size(-1)//self.heads
        for _,_,_,backward,logdet in plans:
            if logdet is None:
                logdet=2*backward.diagonal(dim1=-2,dim2=-1).log().sum(-1)
            total=total-sign*2*multiplicity*logdet.sum((1,2))
        return value*scale,total
