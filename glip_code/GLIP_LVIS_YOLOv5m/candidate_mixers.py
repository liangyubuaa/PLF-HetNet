import math
import torch
from torch import nn
from torch.nn import functional as F

def masked_mean(x,mask):
    return (x*mask[:,:,None].to(x.dtype)).sum(1)/mask.sum(1).clamp_min(1)[:,None]

class BSplineKANLayer(nn.Module):
    def __init__(self,in_features,out_features,grid_size=5,degree=3):
        super().__init__()
        self.in_features=in_features;self.out_features=out_features
        self.grid_size=grid_size;self.degree=degree
        step=2./grid_size
        knots=(torch.arange(-degree,grid_size+degree+1,dtype=torch.float32)*step-1.)
        self.register_buffer("knots",knots.expand(in_features,-1).contiguous())
        self.base_weight=nn.Parameter(torch.empty(out_features,in_features))
        self.spline_weight=nn.Parameter(torch.empty(out_features,in_features,grid_size+degree))
        nn.init.kaiming_uniform_(self.base_weight,a=math.sqrt(5))
        nn.init.normal_(self.spline_weight,std=.01/math.sqrt(in_features))
    def basis(self,x):
        v=x.unsqueeze(-1);g=self.knots
        b=((v>=g[:,:-1])&(v<g[:,1:])).to(x.dtype)
        for degree in range(1,self.degree+1):
            b=((v-g[:,:-(degree+1)])/(g[:,degree:-1]-g[:,:-(degree+1)]))*b[:,:,:-1]+(
                (g[:,degree+1:]-v)/(g[:,degree+1:]-g[:,1:-degree]))*b[:,:,1:]
        return b
    def forward(self,x):
        shape=x.shape[:-1]
        z=x.reshape(-1,self.in_features)
        basis=self.basis(z)
        out=F.linear(F.silu(z),self.base_weight)+F.linear(basis.flatten(1),self.spline_weight.flatten(1))
        return out.reshape(*shape,self.out_features)

class VectorCandidateMixer(nn.Module):
    def __init__(self,kind,width=256,bottleneck=128,dropout=.1):
        super().__init__()
        if kind not in ("mlp","kan"):raise ValueError(kind)
        self.kind=kind
        self.input_norm=nn.LayerNorm(width)
        self.compress=nn.Linear(6*width+6,bottleneck)
        self.latent_norm=nn.LayerNorm(bottleneck)
        layer=BSplineKANLayer if kind=="kan" else nn.Linear
        self.map1=layer(bottleneck,bottleneck)
        self.map2=layer(bottleneck,width)
        self.dropout=nn.Dropout(dropout)
        self.out_norm=nn.LayerNorm(width)
    def forward(self,x,mask):
        clean=torch.where(mask[:,:,None],self.input_norm(x),torch.zeros_like(x))
        z=torch.cat((clean.flatten(1),mask.to(x.dtype)),1)
        z=torch.tanh(self.latent_norm(self.compress(z)))
        z=self.map2(self.dropout(torch.tanh(self.map1(z))))
        return self.out_norm(masked_mean(clean,mask)+z)

def selective_scan(u,delta,A,B,C,D,z=None,valid=None):
    state=u.new_zeros(u.shape[0],u.shape[2],A.shape[1])
    values=[]
    for t in range(u.shape[1]):
        dt=delta[:,t]
        nxt=torch.exp(dt[:,:,None]*A[None,:,:])*state+(dt*u[:,t])[:,:,None]*B[:,t,None,:]
        if valid is not None: nxt=torch.where(valid[:,t,None,None],nxt,state)
        state=nxt
        value=(state*C[:,t,None,:]).sum(-1)+D[None,:]*u[:,t]
        if z is not None:value=value*F.silu(z[:,t])
        if valid is not None:value=torch.where(valid[:,t,None],value,torch.zeros_like(value))
        values.append(value)
    return torch.stack(values,1)

class Mamba1Reference(nn.Module):
    def __init__(self,width=256,state_size=16,conv_size=4,expand=2):
        super().__init__()
        self.width=width;self.state_size=state_size;self.conv_size=conv_size
        self.inner=width*expand;self.dt_rank=math.ceil(width/16)
        self.in_proj=nn.Linear(width,2*self.inner,bias=False)
        self.conv1d=nn.Conv1d(self.inner,self.inner,conv_size,groups=self.inner,padding=conv_size-1)
        self.x_proj=nn.Linear(self.inner,self.dt_rank+2*state_size,bias=False)
        self.dt_proj=nn.Linear(self.dt_rank,self.inner,bias=True)
        nn.init.uniform_(self.dt_proj.weight,-self.dt_rank**-.5,self.dt_rank**-.5)
        dt=torch.exp(torch.rand(self.inner)*(math.log(.1)-math.log(.001))+math.log(.001))
        with torch.no_grad():self.dt_proj.bias.copy_(dt+torch.log(-torch.expm1(-dt)))
        self.A_log=nn.Parameter(torch.arange(1,state_size+1,dtype=torch.float32).log().repeat(self.inner,1))
        self.D=nn.Parameter(torch.ones(self.inner))
        self.A_log._no_weight_decay=True;self.D._no_weight_decay=True
        self.out_proj=nn.Linear(self.inner,width,bias=False)
    def forward(self,x,mask=None):
        xz=self.in_proj(x);u,z=xz.chunk(2,-1)
        if mask is not None:
            u=torch.where(mask[:,:,None],u,torch.zeros_like(u))
            z=torch.where(mask[:,:,None],z,torch.zeros_like(z))
        u=F.silu(self.conv1d(u.transpose(1,2))[:,:,:x.shape[1]].transpose(1,2))
        if mask is not None:u=torch.where(mask[:,:,None],u,torch.zeros_like(u))
        dt,B,C=torch.split(self.x_proj(u),[self.dt_rank,self.state_size,self.state_size],dim=-1)
        dt=F.softplus(self.dt_proj(dt))
        y=selective_scan(u,dt,-self.A_log.exp(),B,C,self.D,z,mask)
        return self.out_proj(y)

class BidirectionalMambaMixer(nn.Module):
    def __init__(self,width=256,layers=2,dropout=.1):
        super().__init__()
        self.forward_blocks=nn.ModuleList([Mamba1Reference(width) for _ in range(layers)])
        self.backward_blocks=nn.ModuleList([Mamba1Reference(width) for _ in range(layers)])
        self.norms=nn.ModuleList([nn.LayerNorm(width) for _ in range(layers)])
        self.dropout=nn.Dropout(dropout)
        self.out_norm=nn.LayerNorm(width)
    def forward(self,x,mask):
        result=x.new_zeros(x.shape[0],x.shape[2])

        patterns=torch.unique(mask,dim=0)
        for pattern in patterns:
            rows=(mask==pattern).all(1).nonzero(as_tuple=False).flatten()
            cols=pattern.nonzero(as_tuple=False).flatten()
            if len(cols)==0:continue
            h=x[rows][:,cols]
            for norm,fw,bw in zip(self.norms,self.forward_blocks,self.backward_blocks):
                z=norm(h)
                update=.5*(fw(z)+bw(z.flip(1)).flip(1))
                h=h+self.dropout(update)
            result[rows]=self.out_norm(h.mean(1))
        return result
