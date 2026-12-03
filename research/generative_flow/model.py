import math
from dataclasses import dataclass
from functools import partial

import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

from research.generative_flow.pyramid import CoarseAffine,CoarseBandAttention,TokenStage,WaveletAttention
from src.architectures.spline_transport import SplineTransport
from src.candidates.directional_tiles import DirectionalTiles
from src.candidates.headwise_tiles import HeadwiseTiles
from src.candidates.stable_slot_transport import hyperbolic_stretch


@dataclass(frozen=True)
class ModelConfig:
    dataset: str
    arm: str
    depth: int
    seed: int
    heads: int = 3
    spline_every: int = 3
    preprocessing: str = "linear_dct"
    energy_scale: bool = False
    spatial_tokens: bool = False
    pyramid: bool = False
    coarse_read_width: int = 0
    coarse_read_local: bool = False
    coarse_reblock: bool = False
    coarse_directional: str = ""
    coarse_affine: bool = False
    coarse_joint: str = ""
    coarse_affine_bands: int = 1
    band_fusion: str = ""
    band_rotation: str = ""
    coarse_band_attention: str = ""
    coarse_band_attention_depth: int = 12
    coarse_band_orientation: str = ""
    coarse_frequency_reblock: bool = False


def geometry(dataset):
    return (28,1,7,13) if dataset=="mnist" else (32,3,8,48)


def dct_basis(size):
    k=torch.arange(size,dtype=torch.float64)[:,None]
    n=torch.arange(size,dtype=torch.float64)[None,:]
    basis=(math.pi/size*k*(n+.5)).cos()*math.sqrt(2/size)
    basis[0]/=math.sqrt(2)
    return basis


def positions():
    axis=math.pi*torch.arange(4,dtype=torch.float64)/2
    pair=torch.cartesian_prod(axis,axis)
    return torch.cat((pair.sin(),pair.cos()),-1)


def coarse_frequency_exchange(channels):
    indices=torch.arange(16*channels*64).reshape(16,channels,4,2,4,2)
    groups=indices.permute(0,2,4,1,3,5).reshape(16,16,channels,2,2)
    first=torch.arange(16)==0
    cross=(first[:,None]|first[None,:])[...,None,None,None]
    exchanged=torch.where(cross,groups.transpose(0,1),groups)
    return exchanged.unflatten(1,(4,4)).permute(0,3,1,4,2,5).flatten()


class ContextRead(nn.Module):
    def __init__(self,address_width,value_width,heads,width,local):
        super().__init__()
        self.heads=heads
        self.local=local
        self.values=nn.Linear(address_width,heads*width)
        self.output=nn.Linear(heads*width,value_width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,statistics,weights):
        features=self.values(statistics).tanh().unflatten(-1,(self.heads,-1)).transpose(1,2)
        if weights is not None:
            features=weights@features
        return self.output(features.transpose(1,2).flatten(-2))


class JointChannelAttention(nn.Module):
    def __init__(self,address,width,heads,rank=3):
        super().__init__()
        self.heads=heads
        self.width=width//heads
        self.rank=rank
        self.query_key=nn.Linear(address,2*rank*width)
        self.strength=nn.Parameter(torch.zeros(heads))

    def skew_pair(self,tensor):
        first,second=tensor.split(self.rank,dim=-2)
        return torch.cat((second,-first),dim=-2)

    def forward(self,context,value,inverse=False):
        b,n,_=value.shape
        shape=(b,n,self.heads,self.width,2*self.rank)
        vectors=self.query_key(context).reshape(shape).transpose(1,2).flatten(2,3).tanh()/math.sqrt(n*self.width)
        packed=value.reshape(b,n,self.heads,self.width).transpose(1,2).flatten(2,3).unsqueeze(-1)
        gram=vectors.mT@vectors
        gain=.5*self.strength.tanh()[None,:,None,None]
        rhs=gain*self.skew_pair(vectors.mT@packed)
        eye=torch.eye(2*self.rank,device=value.device,dtype=value.dtype)
        reduced=eye+gain*self.skew_pair(gram)
        lu,pivots=torch.linalg.lu_factor(reduced)
        determinant=lu.diagonal(dim1=-2,dim2=-1).abs().log().sum((1,2))
        if inverse:
            transported=packed+vectors@rhs
        else:
            transported=packed-vectors@torch.linalg.lu_solve(lu,pivots,rhs)
        out=transported.squeeze(-1).unflatten(-1,(n,self.width)).transpose(1,2).flatten(-2)
        return out,determinant if inverse else -determinant


class AttentionBlock(nn.Module):
    def __init__(self,width,address,heads,kind,energy_scale=False,radix=16,read_width=0,read_local=False,directional="",joint="",
                 joint_only=False,signed_strength=False,orientation=""):
        super().__init__()
        self.address=address
        self.chart=nn.Linear(width-address,address)
        self.location=nn.Linear(address+4,width-address)
        self.motion=nn.Parameter(torch.zeros(address))
        operator=DirectionalTiles if kind=="directional" else HeadwiseTiles
        options={"signed_strength":True} if signed_strength else {}
        self.transport=None if joint_only else operator(address+4,width-address,heads=heads,radix=radix,**options)
        nn.init.normal_(self.location.weight,std=.006)
        nn.init.zeros_(self.location.bias)
        if self.transport is not None and not signed_strength:
            self.transport.strength.data.fill_(-2.2)
        self.energy_scale=nn.Parameter(torch.zeros(heads,4)) if energy_scale else None
        self.context_read=ContextRead(address+4,width-address,heads,read_width,read_local) if read_width else None
        self.directional=directional
        self.directional_gain=nn.Parameter(torch.zeros(heads)) if directional else None
        self.orientation=orientation
        self.orientation_gain=nn.Parameter(torch.zeros(heads)) if orientation else None
        self.joint_mode=joint
        self.joint=JointChannelAttention(address+4,width-address,heads) if joint else None
        self.fusion_scale=nn.Linear(address+4,width-address) if joint_only else None
        if self.fusion_scale is not None:
            nn.init.zeros_(self.location.weight)
            nn.init.zeros_(self.fusion_scale.weight)
            nn.init.zeros_(self.fusion_scale.bias)

    def directional_payload(self,context,pos,value,inverse):
        if self.directional=="position":
            context=torch.cat((torch.zeros_like(context[...,:self.address]),pos),-1)
        indices,valid,restore,weights=next(self.transport.attention_tiles(context))
        selector=torch.diag_embed(valid.to(value.dtype))[None,:,None]
        eye=torch.eye(weights.size(-1),device=value.device,dtype=value.dtype)
        gain=.4*self.directional_gain.tanh()[None,None,:,None,None]
        system=eye+gain*(selector-weights)
        lu,pivots=torch.linalg.lu_factor(system)
        logdet=lu.diagonal(dim1=-2,dim2=-1).abs().log().sum((1,2,3))
        width=value.size(-1)//self.transport.heads
        packed=value[:,indices].unflatten(-1,(self.transport.heads,width)).transpose(2,3)
        output=system@packed if inverse else torch.linalg.lu_solve(lu,pivots,packed)
        return output.transpose(2,3).flatten(-2).flatten(1,2)[:,restore],(width if inverse else -width)*logdet

    def oriented_payload(self,context,pos,value,inverse):
        if self.orientation=="position":
            context=torch.cat((torch.zeros_like(context[...,:self.address]),pos),-1)
        indices,_,restore,weights=next(self.transport.attention_tiles(context))
        skew=weights-weights.mT
        norm=torch.linalg.vector_norm(skew,dim=(-2,-1),keepdim=True)
        gain=.75*self.orientation_gain.tanh()[None,None,:,None,None]
        generator=gain*skew/(1+norm)
        if inverse:
            generator=-generator
        identity=torch.eye(weights.size(-1),device=value.device,dtype=value.dtype)
        width=value.size(-1)//self.transport.heads
        packed=value[:,indices].unflatten(-1,(self.transport.heads,width)).transpose(2,3)
        result=packed-2*torch.linalg.solve(identity+generator,generator@packed)
        return result.transpose(2,3).flatten(-2).flatten(1,2)[:,restore]

    def head_logscale(self,statistic,context):
        token_energy=statistic.square().mean(-1).log1p()
        global_energy=token_energy.mean(-1,keepdim=True)
        _,_,_,attention=next(self.transport.attention_tiles(context))
        read=(attention[:,0]@token_energy[:,None,:,None]).squeeze(-1).transpose(1,2)
        coefficients=self.energy_scale
        logscale=coefficients[:,0]+token_energy[...,None]*coefficients[:,1]
        logscale=logscale+global_energy[...,None]*coefficients[:,2]+(read-global_energy[...,None])*coefficients[:,3]
        return 2*logscale.tanh()

    def forward(self,x,pos,inverse,mismatch=False,static=False):
        raw,value=x.split((self.address,x.size(-1)-self.address),-1)
        s=raw+.3*self.chart(value).tanh()
        motion=.20*self.motion.tanh()
        if inverse:
            s,s_ld=hyperbolic_stretch(s,-motion)
            target=s
        else:
            target,s_ld=hyperbolic_stretch(s,motion)
        statistics=torch.cat((s,pos),-1)
        location=self.location(statistics)
        route=torch.zeros_like(s) if static else (s.roll(1,dims=0) if mismatch else s)
        context=torch.cat((route,pos),-1)
        if self.context_read is not None:
            weights=None if self.context_read.local else next(self.transport.attention_tiles(context))[-1][:,0]
            location=location+self.context_read(statistics,weights)
        payload_ld=0.
        if self.energy_scale is not None:
            head_scale=self.head_logscale(s,context)
            head_width=value.size(-1)//self.transport.heads
            gain=head_scale.repeat_interleave(head_width,dim=-1)
            payload_ld=head_width*head_scale.sum((1,2))
        if self.fusion_scale is not None:
            gain=.7*self.fusion_scale(statistics).tanh()
            payload_ld=gain.sum((1,2))
        scaled=self.energy_scale is not None or self.fusion_scale is not None
        if inverse:
            value=value-location
            if scaled:
                value=value*(-gain).exp()
            if self.orientation_gain is not None:
                value=self.oriented_payload(context,pos,value,True)
        directional_ld=0.
        if inverse and self.directional_gain is not None:
            value,directional_ld=self.directional_payload(context,pos,value,True)
        joint_ld=0.
        if self.joint is not None:
            joint_context=torch.cat((torch.zeros_like(route),pos),-1) if self.joint_mode=="position" else context
            if not inverse:
                value,joint_ld=self.joint(joint_context,value)
        v_ld=0.
        if self.transport is not None:
            value,v_ld=self.transport(context,value,inverse)
        if inverse and self.joint is not None:
            value,joint_ld=self.joint(joint_context,value,True)
        if not inverse:
            if self.directional_gain is not None:
                value,directional_ld=self.directional_payload(context,pos,value,False)
            if self.orientation_gain is not None:
                value=self.oriented_payload(context,pos,value,False)
            if scaled:
                value=value*gain.exp()
            value=value+location
        raw=target-.3*self.chart(value).tanh()
        return torch.cat((raw,value),-1),s_ld.sum((1,2))+v_ld+directional_ld+joint_ld+(-payload_ld if inverse else payload_ld)


class CouplingBlock(nn.Module):
    def __init__(self,width,hidden,address=None):
        super().__init__()
        self.fixed=width//2 if address is None else address
        active=width-self.fixed
        self.qkv=nn.Linear(self.fixed+4,3*hidden)
        self.hidden=nn.Linear(self.fixed+4+hidden,hidden)
        self.output=nn.Linear(hidden,2*active)
        nn.init.normal_(self.output.weight,std=.012)
        nn.init.zeros_(self.output.bias)

    def forward(self,x,pos,inverse,mismatch=False,static=False):
        fixed,active=x.split((self.fixed,x.size(-1)-self.fixed),-1)
        context=torch.cat((fixed,pos),-1)
        q,k,v=self.qkv(context).chunk(3,-1)
        read=scaled_dot_product_attention(q[:,None],k[:,None],v[:,None])[:,0]
        shift,stretch=self.output(self.hidden(torch.cat((context,read),-1)).tanh()).chunk(2,-1)
        scale=.7*stretch.tanh()
        if inverse:
            active=(active-shift)*(-scale).exp()
        else:
            active=active*scale.exp()+shift
        return torch.cat((fixed,active),-1),(-1 if inverse else 1)*scale.sum((1,2))


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


class ImageGenerator(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.config=config
        if config.coarse_frequency_reblock and (config.dataset!="cifar" or config.preprocessing!="logit_dct" or
                                                 config.pyramid or config.spatial_tokens):
            raise ValueError("Coarse frequency reblocking requires the global logit-DCT CIFAR model.")
        if config.coarse_read_width and (not config.pyramid or config.arm=="coupling"):
            raise ValueError("A coarse read requires a wavelet attention model.")
        if config.coarse_reblock and not config.pyramid:
            raise ValueError("Coarse reblocking requires a wavelet hierarchy.")
        if config.coarse_directional and (not config.pyramid or config.arm!="gram" or config.coarse_directional not in ("content","position")):
            raise ValueError("A coarse directional factor requires a Gram wavelet hierarchy and content or position routing.")
        if config.coarse_affine and not config.pyramid:
            raise ValueError("A coarse affine calibration requires a wavelet hierarchy.")
        if config.coarse_affine_bands not in (1,2) or (config.coarse_affine_bands!=1 and not config.coarse_affine):
            raise ValueError("Affine calibration may cover the top band or the two coarser bands.")
        if config.coarse_joint and (not config.pyramid or config.arm!="gram" or config.coarse_joint not in ("content","position")):
            raise ValueError("Joint coarse attention requires a Gram wavelet hierarchy and content or position routing.")
        if config.band_fusion and (config.dataset!="mnist" or config.arm!="gram" or not config.pyramid
                                   or config.coarse_affine_bands!=2 or config.band_fusion not in ("content","position")):
            raise ValueError("Band fusion requires the two-band calibrated MNIST Gram hierarchy and content or position routing.")
        if config.band_rotation and not config.pyramid:
            raise ValueError("Band rotation requires a wavelet hierarchy.")
        if config.coarse_band_attention and (config.dataset!="mnist" or config.arm!="gram" or not config.pyramid or
                                             config.coarse_affine_bands!=2 or config.band_fusion or
                                             config.coarse_band_attention not in ("content","position") or config.coarse_band_attention_depth<1):
            raise ValueError("Coarse band attention requires the calibrated MNIST Gram hierarchy and content or position routing.")
        if config.coarse_band_orientation and (config.coarse_band_attention!="content" or
                                               config.coarse_band_orientation not in ("content","position")):
            raise ValueError("Coarse band orientation requires a content Gram stack and content or position orientation routing.")
        self.side,self.channels,self.tile,address=geometry(config.dataset)
        self.width=self.tile**2*self.channels
        exchange=coarse_frequency_exchange(self.channels) if config.coarse_frequency_reblock else None
        self.register_buffer("frequency_exchange",exchange,persistent=False)
        self.register_buffer("mean",torch.zeros(()) if config.pyramid else torch.zeros(16,self.width))
        if config.preprocessing=="copula":
            dimensions=self.side**2*self.channels
            cdf=torch.linspace(0,1,257,dtype=torch.float64).expand(dimensions,-1).clone()
            self.register_buffer("cdf",cdf)
            self.register_buffer("gaussian_center",torch.zeros(dimensions))
            self.register_buffer("whiten",torch.eye(dimensions))
            self.register_buffer("color",torch.eye(dimensions))
            self.register_buffer("copula_ld",torch.tensor(0.))
        self.pyramid=None
        self.coarse_affine=None
        self.band_fusion=None
        self.coarse_band_attention=None
        if config.pyramid:
            if config.depth<3 or config.spatial_tokens or config.arm=="hybrid":
                raise ValueError("The wavelet hierarchy needs at least three stages and one common attention family.")
            finer=max(1,config.depth//4)
            depths=(finer,finer,config.depth-2*finer)
            mnist=config.dataset=="mnist"
            grid=(7,7) if mnist else (4,4)
            coarse_grid=(7,1) if mnist else grid
            self.pyramid=WaveletAttention(self.side,self.channels,grid,coarse_grid,depths,config.heads,
                                          self.pyramid_block,transpose=mnist,
                                          coarse_factory=partial(self.pyramid_block,coarse=True),reblock=config.coarse_reblock,
                                          band_rotation=config.band_rotation)
            if config.coarse_affine:
                self.coarse_affine=CoarseAffine(sum(self.pyramid.latent_sizes[-config.coarse_affine_bands:]))
            if config.coarse_band_attention:
                self.coarse_band_attention=CoarseBandAttention(self.side//4,config.coarse_band_attention_depth,config.heads,
                                                                self.coarse_band_block)
            if config.band_fusion:
                side=self.side//4
                self.band_fusion=TokenStage(side,(side,side),4,1,6,1,self.fusion_block,
                                            torch.Generator().manual_seed(41621),splines=False)
                terminal_order=torch.arange(self.band_fusion.width)
                for order in self.band_fusion.order:
                    terminal_order=terminal_order[order]
                self.band_fusion.register_buffer("terminal_order",terminal_order)
                self.band_fusion.register_buffer("terminal_restore",terminal_order.argsort())
            return
        basis_size=self.tile if config.spatial_tokens else self.side
        basis=dct_basis(basis_size).float()
        self.register_buffer("dct",basis)
        self.register_buffer("dct_inverse",torch.linalg.inv(basis.double()).float())
        self.frequency_multiplicity=2*basis_size*self.channels*(self.side//basis_size)**2
        self.register_buffer("frequency_ld",(self.frequency_multiplicity*torch.linalg.slogdet(basis.double()).logabsdet).float())
        self.register_buffer("pos",positions().float())
        self.register_buffer("std",torch.ones(16,self.width))
        rng=torch.Generator().manual_seed(88736)
        order=torch.stack([torch.randperm(self.width,generator=rng) for _ in range(config.depth)])
        self.register_buffer("permutation",order)
        self.register_buffer("reverse_permutation",order.argsort(-1))
        target=parameter_count(AttentionBlock(self.width,address,config.heads,"gram"))
        hidden=min(range(4,90),key=lambda h:abs(parameter_count(CouplingBlock(self.width,h))-target))
        self.blocks=nn.ModuleList()
        for index in range(config.depth):
            if config.arm=="coupling":
                block=CouplingBlock(self.width,hidden)
            else:
                kind="directional" if config.arm=="directional" or (config.arm=="hybrid" and index%2) else "gram"
                block=AttentionBlock(self.width,address,config.heads,kind,config.energy_scale)
            self.blocks.append(block)
        self.splines=nn.ModuleDict({str(i):SplineTransport(self.width,bins=6,bound=7.)
            for i in range(config.depth) if (i+1)%config.spline_every==0 or i==config.depth-1})
        self.bias=nn.Parameter(torch.zeros(self.width))
        self.scale=nn.Parameter(torch.zeros(self.width))

    def pyramid_block(self,width,address,heads,tokens,coarse=False):
        config=self.config
        kind="directional" if config.arm=="directional" else "gram"
        read_width=config.coarse_read_width if coarse else 0
        directional=config.coarse_directional if coarse else ""
        joint=config.coarse_joint if coarse else ""
        block=AttentionBlock(width,address,heads,kind,config.energy_scale,radix=tokens,
                             read_width=read_width,read_local=config.coarse_read_local,directional=directional,joint=joint)
        if config.arm!="coupling":
            return block
        target=parameter_count(block)
        hidden=min(range(1,90),key=lambda h:abs(parameter_count(CouplingBlock(width,h,address))-target))
        return CouplingBlock(width,hidden,address)

    def fusion_block(self,width,address,heads,tokens):
        return AttentionBlock(width,address,heads,"gram",radix=tokens,joint=self.config.band_fusion,joint_only=True)

    def coarse_band_block(self,width,address,heads,tokens):
        block=AttentionBlock(width,address,heads,"gram",radix=tokens,signed_strength=True,
                             orientation=self.config.coarse_band_orientation)
        nn.init.zeros_(block.location.weight)
        return block

    def attend_coarse_bands(self,x,inverse,mismatch):
        fine,middle,top=x.flatten(1).split(self.pyramid.latent_sizes,dim=-1)
        side=self.coarse_band_attention.side
        values=torch.cat((middle.unflatten(-1,(side,side,3)),top.unflatten(-1,(side,side,1))),-1)
        output,ld=self.coarse_band_attention(values,inverse,mismatch,self.config.coarse_band_attention=="position")
        return torch.cat((fine,output[...,:3].flatten(1),output[...,3].flatten(1)),-1).reshape_as(x),ld

    def fuse_bands(self,x,inverse,mismatch):
        fine_size,mid_size,top_size=self.pyramid.latent_sizes
        fine,middle,top=x.flatten(1).split((fine_size,mid_size,top_size),dim=-1)
        tokens=torch.cat((middle.unflatten(-1,(self.band_fusion.tokens,3)),top.unsqueeze(-1)),-1)
        if inverse:
            tokens=tokens[...,self.band_fusion.terminal_order]
        output,ld=self.band_fusion(tokens,inverse=inverse,mismatch=mismatch)
        if not inverse:
            output=output[...,self.band_fusion.terminal_restore]
        return torch.cat((fine,output[...,:3].flatten(1),output[...,3]),-1).reshape_as(x),ld

    def pack_patches(self,pixels):
        shape=(-1,self.channels,4,self.tile,4,self.tile)
        return pixels.reshape(shape).permute(0,2,4,1,3,5).reshape(-1,16,self.width)

    def unpack_patches(self,patches):
        shape=(-1,4,4,self.channels,self.tile,self.tile)
        return patches.reshape(shape).permute(0,3,1,4,2,5).reshape(-1,self.channels,self.side,self.side)

    def reblock_frequency_tokens(self,tokens):
        if self.frequency_exchange is None:
            return tokens
        return tokens.flatten(1)[:,self.frequency_exchange].reshape_as(tokens)

    def pixels_to_coefficients(self,pixels):
        if self.pyramid is not None:
            return self.pack_patches(pixels)
        if self.config.spatial_tokens:
            patches=self.pack_patches(pixels).unflatten(-1,(self.channels,self.tile,self.tile))
            return (self.dct@patches@self.dct.mT).flatten(2)
        return self.reblock_frequency_tokens(self.pack_patches(self.dct@pixels@self.dct.mT))

    def coefficients_to_pixels(self,coefficients):
        if self.pyramid is not None:
            return self.unpack_patches(coefficients)
        if self.config.spatial_tokens:
            patches=coefficients.unflatten(-1,(self.channels,self.tile,self.tile))
            return self.unpack_patches(self.dct_inverse@patches@self.dct_inverse.mT)
        x=self.unpack_patches(self.reblock_frequency_tokens(coefficients))
        return self.dct_inverse@x@self.dct_inverse.mT

    def encode(self,pixels,mismatch=False):
        x,pre_ld=self.preprocess(pixels)
        z,ld=self.transform(x,mismatch=mismatch)
        return z,ld+pre_ld

    def preprocess(self,pixels):
        prepared,pre_ld=self.pixel_chart(pixels)
        if self.pyramid is not None:
            return self.pack_patches(prepared),pre_ld
        x=(self.pixels_to_coefficients(prepared)-self.mean)/self.std
        return x,-self.std.log().sum()+self.frequency_ld+pre_ld

    def decode(self,z):
        x,ld=self.transform(z,inverse=True)
        pixels,pre_ld=self.unpreprocess(x)
        return pixels,ld+pre_ld

    def unpreprocess(self,x):
        ld=x.new_zeros(len(x))
        if self.pyramid is not None:
            state=self.unpack_patches(x)
            affine_ld=0.
        else:
            state=self.coefficients_to_pixels(x*self.std+self.mean)
            affine_ld=self.std.log().sum()-self.frequency_ld
        if self.config.preprocessing=="copula":
            rank=(state.flatten(1)@self.color.mT+self.gaussian_center).double()
            distance=(.5*torch.special.erfc(rank.abs()/math.sqrt(2))).mT.contiguous()
            upper=rank.mT>0
            survival=(1-self.cdf.flip(-1)).contiguous()
            lower_index=torch.searchsorted(self.cdf,distance,right=True).sub(1).clamp(0,255)
            upper_index=torch.searchsorted(survival,distance,right=True).sub(1).clamp(0,255)
            left=torch.where(upper,255-upper_index,lower_index)
            lower=self.cdf.gather(1,left)
            higher=self.cdf.gather(1,left+1)
            mass=higher-lower
            from_low=(distance-lower)/mass
            from_high=(distance-(1-higher))/mass
            pixels=torch.where(upper,left+1-from_high,left+from_low).mT.reshape_as(state)
            ld=ld-self.copula_ld+(-.5*rank.square()-.5*math.log(2*math.pi)-mass.mT.log()).sum(-1).to(ld)
        elif self.config.preprocessing in ("logit","logit_dct"):
            logits=state.double()
            tail=torch.where(logits>0,-logits,logits).sigmoid()
            pixels=256*torch.where(logits>0,1-tail,tail)
            slope=math.log(256)-torch.nn.functional.softplus(state)-torch.nn.functional.softplus(-state)
            ld=ld+slope.flatten(1).sum(-1)
        else:
            pixels=state
        return pixels,ld+affine_ld

    def pixel_chart(self,pixels):
        if self.config.preprocessing=="copula":
            normal,det=self.fit_gaussian_rank(pixels)
            return ((normal-self.gaussian_center)@self.whiten.mT).reshape_as(pixels),det+self.copula_ld
        if self.config.preprocessing=="linear_dct":
            return pixels,pixels.new_zeros(len(pixels))
        p=pixels.double()/256
        logp=p.log()
        logq=torch.log1p(-p)
        return (logp-logq).to(self.mean),(-math.log(256)-logp-logq).flatten(1).sum(-1).to(self.mean)

    def fit_gaussian_rank(self,pixels):
        flat=pixels.flatten(1).mT.contiguous().double()
        left=flat.long().clamp(0,255)
        lower=self.cdf.gather(1,left)
        upper=self.cdf.gather(1,left+1)
        mass=upper-lower
        fraction=flat-left
        p=lower+fraction*mass
        q=(1-upper)+(1-fraction)*mass
        normal=torch.where(p<.5,torch.special.ndtri(p),-torch.special.ndtri(q)).mT
        determinant=(mass.mT.log()+.5*(normal.square()+math.log(2*math.pi))).sum(-1)
        return normal.to(self.mean),determinant.to(self.mean)

    def transform(self,x,inverse=False,mismatch=False):
        if self.pyramid is not None:
            static=self.config.arm=="static"
            if inverse:
                fusion_ld=0.
                if self.band_fusion is not None:
                    x,fusion_ld=self.fuse_bands(x,True,mismatch)
                affine_ld=0.
                if self.coarse_affine is not None:
                    x,affine_ld=self.coarse_affine(x,inverse=True)
                coarse_band_ld=0.
                if self.coarse_band_attention is not None:
                    x,coarse_band_ld=self.attend_coarse_bands(x,True,mismatch)
                image,ld=self.pyramid.decode(x.flatten(1),mismatch,static)
                return self.pack_patches(image),ld+affine_ld+fusion_ld+coarse_band_ld
            z,ld=self.pyramid.encode(self.unpack_patches(x),mismatch,static)
            if self.coarse_band_attention is not None:
                z,coarse_band_ld=self.attend_coarse_bands(z,False,mismatch)
                ld=ld+coarse_band_ld
            if self.coarse_affine is not None:
                z,affine_ld=self.coarse_affine(z)
                ld=ld+affine_ld
            if self.band_fusion is not None:
                z,fusion_ld=self.fuse_bands(z,False,mismatch)
                ld=ld+fusion_ld
            return z.reshape_as(x),ld
        features=1.2*self.scale.tanh()
        pos=self.pos.expand(len(x),-1,-1)
        total=x.new_zeros(len(x))+16*features.sum()
        if inverse:
            x=(x-self.bias)*(-features).exp()
            total=-total
        indices=list(range(len(self.blocks)))
        for index in reversed(indices) if inverse else indices:
            key=str(index)
            if inverse and key in self.splines:
                x,ld=self.splines[key].inverse(x)
                total=total+ld
            if not inverse:
                x=x[...,self.permutation[index]]
            x,ld=self.blocks[index](x,pos,inverse,mismatch,self.config.arm=="static")
            total=total+ld
            if inverse:
                x=x[...,self.reverse_permutation[index]]
            elif key in self.splines:
                x,ld=self.splines[key](x)
                total=total+ld
        if not inverse:
            x=x*features.exp()+self.bias
        return x,total


def bits_per_dimension(z,logdet):
    return (.5*(z.square().mean((1,2))+math.log(2*math.pi))-logdet/(z.size(1)*z.size(2)))/math.log(2)
