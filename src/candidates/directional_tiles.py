import torch

from src.candidates.headwise_tiles import HeadwiseTiles


class DirectionalTiles(HeadwiseTiles):
    def __init__(self,address_width,value_width,heads=3,radix=4,static=False,balance_mean=False):
        super().__init__(address_width,value_width,heads,radix,static)
        self.balance_mean = balance_mean

    def plans(self,address):
        strength = self.strength.sigmoid()[None,None,:,None,None]
        plans = []
        for indices,valid,restore,weight in self.attention_tiles(address):
            mask = valid.to(address.dtype)
            count = mask.sum(-1)
            if self.balance_mean:
                mean = weight.sum(-2)/count[None,:,None,None]
                uniform = mask/count[:,None]
                adjustment = mean-uniform[None,:,None,:]
                weight = weight-mask[None,:,None,:,None]*adjustment.unsqueeze(-2)
            selector = torch.diag_embed(mask)[None,:,None]
            eye = torch.eye(weight.size(-1),device=address.device,dtype=address.dtype)
            system = eye+strength*(selector-weight)
            lu,pivots = torch.linalg.lu_factor(system)
            logdet = lu.diagonal(dim1=-2,dim2=-1).abs().log().sum(-1)
            plans.append((indices,restore,system,(lu,pivots),logdet))
        return plans

    def tiles(self,values,plan,inverse):
        positions,restore,system,factor,_ = plan
        packed = values[:,positions].unflatten(-1,(self.heads,-1)).transpose(2,3)
        result = system@packed if inverse else torch.linalg.lu_solve(*factor,packed)
        return result.transpose(2,3).flatten(-2).flatten(1,2)[:,restore]
