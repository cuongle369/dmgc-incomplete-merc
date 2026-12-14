import math
import torch
from torch import nn
from torch.nn import functional as F

class GraphNet(nn.Module):
 def __init__(self,widths,graph,variant,hops,window,classes=6,*,same_modality=False):
  super().__init__();d=128;self.classes=classes;self.graph=graph;self.variant=variant;self.hops=hops;self.window=window;self.same_modality=same_modality
  self.enc=nn.ModuleList([nn.Sequential(nn.Linear(w,d),nn.GELU(),nn.LayerNorm(d),nn.Dropout(.3)) for w in widths])
  self.identity=nn.Parameter(torch.randn(3,d)*.02);self.empty=nn.Parameter(torch.zeros(d));self.missing=nn.Parameter(torch.randn(3,d)*.02)
  self.q=nn.ModuleList([nn.Linear(d,d) for _ in range(hops)]);self.k=nn.ModuleList([nn.Linear(d,d) for _ in range(hops)]);self.v=nn.ModuleList([nn.Linear(d,d) for _ in range(hops)])
  self.rel=nn.ParameterList([nn.Parameter(torch.zeros(4)) for _ in range(hops)]) if graph=='speaker_time' else nn.ParameterList([])
  self.local=nn.Linear(d,classes);self.context=nn.Linear(d,classes);self.mask_gate=nn.Sequential(nn.Linear(3,32),nn.GELU(),nn.Linear(32,1))
  self.generators=nn.ModuleList();self.fusion=nn.ModuleList();self.cq=nn.ModuleList();self.ck=nn.ModuleList();self.cv=nn.ModuleList()
  if variant!='no_recovery':
   for _ in range(3):
    self.generators.append(nn.Sequential(nn.Linear(259 if variant=='concat' else 131,d),nn.GELU(),nn.Linear(d,d)))
    if variant=='gated':self.fusion.append(nn.Sequential(nn.Linear(259,d),nn.Sigmoid()))
    if variant=='cross_attention':
     self.cq.append(nn.Linear(131,d));self.ck.append(nn.Linear(d,d));self.cv.append(nn.Linear(d,d))
 @staticmethod
 def attend(q,k,v,allowed,bias=None):
  score=q@k.T/math.sqrt(128)
  if bias is not None:score=score+bias
  a=score.masked_fill(~allowed,-1e4).softmax(-1)*allowed
  a=a/a.sum(-1,keepdim=True).clamp_min(1e-8)
  return a@v
 def forward(self,x,mask,speaker):
  n=len(mask);pos=torch.arange(n,device=mask.device)
  z=torch.stack([e(torch.where(mask[:,i,None].bool(),a,0))+self.identity[i] for i,(e,a) in enumerate(zip(self.enc,x))],1)*mask[:,:,None]
  count=mask.sum(1,keepdim=True);h=z.sum(1)/count.clamp_min(1);h=torch.where(count>0,h,self.empty)
  near=(pos[:,None]-pos[None,:]).abs()<=self.window;external=near&(pos[:,None]!=pos[None,:]);source=count[:,0]>0
  if self.graph=='speaker_time':
   allowed=external&source[None,:];same=speaker[:,None]==speaker[None,:];past=pos[None,:]<pos[:,None];relations=(~same).long()*2+(~past).long()
   nodes=h;ctx=torch.zeros_like(h)
   for l in range(self.hops):
    ctx=self.attend(self.q[l](nodes),self.k[l](nodes),self.v[l](nodes),allowed,self.rel[l][relations]);nodes=h+ctx
   rc=ctx[:,None,:].expand(-1,3,-1);tokens=nodes;recovery_allowed=allowed;token_source=source
  else:
   u=pos.repeat_interleave(3);modal=torch.arange(3,device=mask.device).repeat(n);observed=mask.reshape(-1).bool()
   allowed=near[u[:,None],u[None,:]]&(modal[:,None]!=modal[None,:])&observed[None,:]
   if self.same_modality:
    allowed=near[u[:,None],u[None,:]]&((u[:,None]!=u[None,:])|(modal[:,None]!=modal[None,:]))&observed[None,:]
   initial=torch.where(observed[:,None],z.reshape(-1,128),self.missing[modal]);nodes=initial
   for l in range(self.hops):
    msg=self.attend(self.q[l](nodes),self.k[l](nodes),self.v[l](nodes),allowed);nodes=initial+msg
   rc=msg.reshape(n,3,128);tokens=nodes;token_source=observed
   # Context head only reads external observed nodes. Multi-hop source embeddings can contain return paths.
   recovery_allowed=near[:,u]&observed[None,:]
   ca=external[:,u]&observed[None,:]
   ctx=self.attend(self.q[-1](h),self.k[-1](tokens),self.v[-1](tokens),ca)
  available=(external&source[None,:]).any(-1)
  pred=[]
  for i,generator in enumerate(self.generators):
   c=rc[:,i];inp=torch.cat([h,c,mask],-1)
   if self.variant=='concat':candidate=generator(inp)
   elif self.variant=='gated':
    weight=self.fusion[i](inp);candidate=generator(torch.cat([(1-weight)*h+weight*c,mask],-1))
   else:
    query=self.cq[i](torch.cat([h+self.identity[i],mask],-1));read=self.attend(query,self.ck[i](tokens),self.cv[i](tokens),recovery_allowed)
    candidate=generator(torch.cat([read,mask],-1))
   pred.append(candidate)
  generated=torch.stack(pred,1) if pred else torch.zeros_like(z)
  r=h if self.variant=='no_recovery' else (z+generated*(1-mask)[:,:,None]).sum(1)/3
  local=self.local(r);context=self.context(ctx);gate=self.mask_gate(mask).sigmoid()*available[:,None]
  logits=(1-gate)*local.log_softmax(-1)+gate*context.log_softmax(-1)
  return dict(logits=logits,local=local,context=context,gate=gate[:,0],available=available,generated=generated,z=z,ctx=ctx,r=r)
 def recovery_loss(self,x,mask,out):
  mode=self.training;self.eval()
  with torch.no_grad():target=torch.stack([e(a)+self.identity[i] for i,(e,a) in enumerate(zip(self.enc,x))],1)
  self.train(mode);err=2*(out['generated']-target).square().mean(-1);hidden=~mask.bool()
  return err[hidden].mean() if hidden.any() else err.sum()*0
