import math

import torch
from torch import nn

from src.architectures.spline_transport import SplineTransport


def affine_coarse_latents(x,center,lower,inverse=False):
    flat=x.flatten(1)
    width=len(center)
    top=flat[:,-width:].to(lower)
    if inverse:
        top=top@lower.mT+center
    else:
        top=torch.linalg.solve_triangular(lower,(top-center).mT,upper=False).mT
    logdet=lower.diagonal().log().sum().to(x)
    return torch.cat((flat[:,:-width],top.to(x)),-1).reshape_as(x),logdet if inverse else -logdet


class CoarseAffine(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer("center",torch.zeros(width,dtype=torch.float64))
        self.register_buffer("lower",torch.eye(width,dtype=torch.float64))

    def forward(self,x,inverse=False):
        return affine_coarse_latents(x,self.center,self.lower,inverse)


def haar(image):
    a=image[...,::2,::2]
    b=image[...,::2,1::2]
    c=image[...,1::2,::2]
    d=image[...,1::2,1::2]
    low=(a+b+c+d)*.5
    details=torch.cat((a-b+c-d,a+b-c-d,a-b-c+d),dim=1)*.5
    return low,details


def inverse_haar(low,details):
    horizontal,vertical,diagonal=details.chunk(3,dim=1)
    a=low+horizontal+vertical+diagonal
    b=low-horizontal+vertical-diagonal
    c=low+horizontal-vertical-diagonal
    d=low-horizontal-vertical+diagonal
    top=torch.stack((a,b),dim=-1).flatten(-2)
    bottom=torch.stack((c,d),dim=-1).flatten(-2)
    return torch.stack((top,bottom),dim=-2).flatten(-3,-2)*.5


def position_grid(rows,columns):
    row=2*math.pi*torch.arange(rows,dtype=torch.float64)/rows
    column=2*math.pi*torch.arange(columns,dtype=torch.float64)/columns
    position=torch.cartesian_prod(row,column)
    return torch.cat((position.sin(),position.cos()),dim=-1).float()


class CoarseBandAttention(nn.Module):
    def __init__(self,side,depth,heads,block_factory):
        super().__init__()
        self.side=side
        self.register_buffer("position",position_grid(side,1))
        generator=torch.Generator().manual_seed(48312)
        order=torch.stack([torch.randperm(4*side,generator=generator) for _ in range(depth)])
        self.register_buffer("order",order)
        self.register_buffer("restore",order.argsort(-1))
        self.blocks=nn.ModuleList(block_factory(4*side,side,heads,side) for _ in range(depth))

    def forward(self,x,inverse=False,mismatch=False,static=False):
        position=self.position.expand(len(x),-1,-1)
        total=x.new_zeros(len(x))
        indices=reversed(range(len(self.blocks))) if inverse else range(len(self.blocks))
        for index in indices:
            if index%2:
                x=x.transpose(1,2)
            packed=x.flatten(2)[...,self.order[index]]
            packed,ld=self.blocks[index](packed,position,inverse,mismatch,static)
            x=packed[...,self.restore[index]].unflatten(-1,(self.side,4))
            if index%2:
                x=x.transpose(1,2)
            total=total+ld
        return x,total


def boundary_exchange(side,patch):
    order=torch.arange(side)
    if patch>=2:
        border=torch.arange(patch,side,patch)
        order[border-1]=border
        order[border]=border-1
    return order


class TokenStage(nn.Module):
    def __init__(self,side,grid,channels,address,depth,heads,block_factory,generator,transpose=False,bands=False,reblock=False,
                 splines=True,band_rotation=""):
        super().__init__()
        self.side=side
        self.rows,self.columns=grid
        if side%self.rows or side%self.columns or depth<1:
            raise ValueError("The stage grid must divide its spatial resolution and have at least one layer.")
        self.patch_width=side//self.columns
        self.patch_height=side//self.rows
        self.tokens=self.rows*self.columns
        self.width=channels*self.patch_width*self.patch_height
        self.address=address
        self.transpose=transpose
        self.reblock=reblock
        if not 0<address<self.width or (self.width-address)%heads or (transpose and self.width!=self.tokens):
            raise ValueError("The stage chart must leave complete attention heads and transpose a square token array.")
        if band_rotation and (not bands or self.width!=4*address or band_rotation not in ("cross","detail")):
            raise ValueError("Band rotation requires a packed Haar stage and cross or detail rotation.")
        self.band_angles=nn.Parameter(torch.zeros(depth,address)) if band_rotation else None
        detail_groups=tuple(index%3+1 for index in range(depth)) if band_rotation else ()
        self.band_pairs=tuple((0 if band_rotation=="cross" else group%3+1,group) for group in detail_groups)
        self.register_buffer("position",position_grid(*grid))
        if reblock:
            self.register_buffer("exchange_rows",boundary_exchange(side,self.patch_height))
            self.register_buffer("exchange_columns",boundary_exchange(side,self.patch_width))
        self.register_buffer("mean",torch.zeros(self.tokens,self.width))
        self.register_buffer("std",torch.ones(self.tokens,self.width))
        if bands:
            permutations=[torch.cat((torch.randperm(address,generator=generator),
                                      address+torch.randperm(self.width-address,generator=generator))) for _ in range(depth)]
        else:
            permutations=[torch.randperm(self.width,generator=generator) for _ in range(depth)]
        order=torch.stack(permutations)
        self.register_buffer("order",order)
        self.register_buffer("reverse_order",order.argsort(-1))
        self.blocks=nn.ModuleList(block_factory(self.width,address,heads,self.tokens) for _ in range(depth))
        self.splines=nn.ModuleDict({str(i):SplineTransport(self.width,bins=6,bound=7.)
            for i in range(depth) if splines and ((i+1)%3==0 or i==depth-1)})

    def pack(self,image):
        shape=(-1,image.shape[1],self.rows,self.patch_height,self.columns,self.patch_width)
        return image.reshape(shape).permute(0,2,4,1,3,5).reshape(len(image),self.tokens,-1)

    def unpack(self,tokens):
        shape=(-1,self.rows,self.columns,tokens.size(-1)//(self.patch_height*self.patch_width),
               self.patch_height,self.patch_width)
        return tokens.reshape(shape).permute(0,3,1,4,2,5).reshape(len(tokens),-1,self.side,self.side)

    def exchange(self,tokens):
        image=self.unpack(tokens)
        return self.pack(image[...,self.exchange_rows,:][...,self.exchange_columns])

    def rotate_bands(self,x,index,inverse):
        first,second=self.band_pairs[index]
        bands=list(x.split(self.address,-1))
        a,b=bands[first],bands[second]
        angle=self.band_angles[index]
        cosine=angle.cos()
        sine=angle.sin()
        if inverse:
            sine=-sine
        bands[first]=cosine*a-sine*b
        bands[second]=sine*a+cosine*b
        return torch.cat(bands,-1)

    def forward(self,x,inverse=False,mismatch=False,static=False):
        pos=self.position.expand(len(x),-1,-1)
        total=x.new_zeros(len(x))
        for index in reversed(range(len(self.blocks))) if inverse else range(len(self.blocks)):
            key=str(index)
            exchanged=self.reblock and index%2
            if exchanged:
                x=self.exchange(x)
            if self.transpose and index%2:
                x=x.mT
            if inverse and key in self.splines:
                x,ld=self.splines[key].inverse(x)
                total=total+ld
            if not inverse:
                x=x[...,self.order[index]]
            if self.band_angles is not None:
                x=self.rotate_bands(x,index,False)
            x,ld=self.blocks[index](x,pos,inverse,mismatch,static)
            if self.band_angles is not None:
                x=self.rotate_bands(x,index,True)
            total=total+ld
            if inverse:
                x=x[...,self.reverse_order[index]]
            elif key in self.splines:
                x,ld=self.splines[key](x)
                total=total+ld
            if self.transpose and index%2:
                x=x.mT
            if exchanged:
                x=self.exchange(x)
        return x,total


class WaveletAttention(nn.Module):
    def __init__(self,side,channels,grid,coarse_grid,depths,heads,block_factory,transpose=False,coarse_factory=None,reblock=False,
                 band_rotation=""):
        super().__init__()
        patch_area=(side//2//grid[0])*(side//2//grid[1])
        address=channels*patch_area
        generator=torch.Generator().manual_seed(88736)
        self.stages=nn.ModuleList([
            TokenStage(side//2,grid,4*channels,address,depths[0],heads,block_factory,generator,bands=True,band_rotation=band_rotation),
            TokenStage(side//4,grid,4*channels,address//4,depths[1],heads,block_factory,generator,bands=True,band_rotation=band_rotation),
        ])
        coarse_width=channels*(side//4//coarse_grid[0])*(side//4//coarse_grid[1])
        width_residue=coarse_width%heads
        coarse_address=width_residue or heads
        self.coarse=TokenStage(side//4,coarse_grid,channels,coarse_address,depths[2],heads,
                               coarse_factory or block_factory,generator,transpose,reblock=reblock)
        self.channels=channels
        self.latent_sizes=tuple(stage.tokens*(stage.width-stage.address) for stage in self.stages)+(self.coarse.tokens*self.coarse.width,)

    def calibration_features(self,image):
        features=[]
        for stage in self.stages:
            image,details=haar(image)
            features.append(stage.pack(torch.cat((image,details),dim=1)))
        return features+[self.coarse.pack(image)]

    def encode(self,image,mismatch=False,static=False,use_blocks=True):
        total=image.new_zeros(len(image))
        leaves=[]
        for stage in self.stages:
            low,details=haar(image)
            packed=stage.pack(torch.cat((low,details),dim=1))
            x=(packed-stage.mean)/stage.std
            total=total-stage.std[:,stage.address:].log().sum()
            if use_blocks:
                x,ld=stage(x,mismatch=mismatch,static=static)
                total=total+ld
            coarse,detail=x.split((stage.address,stage.width-stage.address),dim=-1)
            leaves.append(detail.flatten(1))
            image=stage.unpack(coarse*stage.std[:,:stage.address]+stage.mean[:,:stage.address])
        x=self.coarse.pack(image)
        top=(x-self.coarse.mean)/self.coarse.std
        total=total-self.coarse.std.log().sum()
        if use_blocks:
            top,ld=self.coarse(top,mismatch=mismatch,static=static)
            total=total+ld
        return torch.cat(leaves+[top.flatten(1)],dim=-1),total

    def decode(self,flat,mismatch=False,static=False,use_blocks=True):
        *leaves,top=flat.split(self.latent_sizes,dim=-1)
        top=top.unflatten(-1,(self.coarse.tokens,self.coarse.width))
        total=flat.new_zeros(len(flat))+self.coarse.std.log().sum()
        x=top
        if use_blocks:
            x,ld=self.coarse(top,inverse=True,mismatch=mismatch,static=static)
            total=total+ld
        image=self.coarse.unpack(x*self.coarse.std+self.coarse.mean)
        for stage,leaf in zip(reversed(self.stages),reversed(leaves)):
            detail=leaf.unflatten(-1,(stage.tokens,stage.width-stage.address))
            coarse=(stage.pack(image)-stage.mean[:,:stage.address])/stage.std[:,:stage.address]
            x=torch.cat((coarse,detail),dim=-1)
            total=total+stage.std[:,stage.address:].log().sum()
            if use_blocks:
                x,ld=stage(x,inverse=True,mismatch=mismatch,static=static)
                total=total+ld
            low,details=stage.unpack(x*stage.std+stage.mean).split((self.channels,3*self.channels),dim=1)
            image=inverse_haar(low,details)
        return image,total
