import json,time,random,hashlib,os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import accuracy_score,f1_score,precision_recall_fscore_support
from .data import prepare,partition,FEATURE_HASH
from .features import file_sha256
from .net import GraphNet
VARIANTS=['no_recovery','concat','gated','cross_attention']
def masks(n,rng):
 if rng.random()<.5:
  coal=rng.integers(0,8,n);return ((coal[:,None]>>np.arange(3))&1).astype(np.float32)
 return (rng.random((n,3))>=rng.random()).astype(np.float32)
def evaluate(model,part,rate=0,protocol='bernoulli',pattern=None,conflict=None):
 model.eval();rows=[]
 with torch.no_grad():
  for vid,d in sorted(part.items()):
   seed=int(hashlib.sha256(('mask12345:'+vid).encode()).hexdigest()[:8],16);rng=np.random.default_rng(seed)
   m=np.tile(pattern,(d['n'],1)).astype(np.float32) if pattern is not None else (rng.random((d['n'],3))>=rate).astype(np.float32)
   if protocol=='nonempty' and pattern is None:
    ids=np.where(m.sum(1)==0)[0];choice=np.random.default_rng(seed+991).integers(0,3,len(ids));m[ids,choice]=1
   x=[d[k] for k in ['text','audio','visual']]
   if conflict is not None:
    x=list(x);permutation=np.random.default_rng(seed+17).permutation(d['n']);x[conflict]=x[conflict][permutation]
   out=model(x,torch.as_tensor(m,device='cuda'),d['speaker']);p=out['logits'].softmax(-1)
   rows.append(dict(vid=vid,ids=d['utterance_ids'],labels=d['labels'].tolist(),mask=m.tolist(),probs=p.tolist(),local_probs=out['local'].softmax(-1).tolist(),context_probs=out['context'].softmax(-1).tolist(),gate=out['gate'].tolist(),available=out['available'].tolist()))
 y=np.concatenate([r['labels'] for r in rows]);p=np.concatenate([r['probs'] for r in rows]);pred=p.argmax(1);m=np.concatenate([r['mask'] for r in rows]);lp=np.concatenate([r['local_probs'] for r in rows]).argmax(1)
 pr,re,ff,sup=precision_recall_fscore_support(y,pred,labels=range(model.classes),zero_division=0)
 metric=dict(accuracy=float(accuracy_score(y,pred)),weighted_f1=float(f1_score(y,pred,average='weighted',zero_division=0)),macro_f1=float(f1_score(y,pred,average='macro',zero_division=0)),realized_missing=float(1-m.mean()),allmissing=float((m.sum(1)==0).mean()),perclass=dict(precision=pr.tolist(),recall=re.tolist(),f1=ff.tolist(),support=sup.tolist()),fixed=int(((lp!=y)&(pred==y)).sum()),harmed=int(((lp==y)&(pred!=y)).sum()),observed_groups={})
 for k in range(4):
  use=m.sum(1)==k;metric['observed_groups'][str(k)]=dict(count=int(use.sum()),accuracy=float((pred[use]==y[use]).mean()) if use.any() else None)
 assert np.isfinite(p).all()
 return metric,rows
def worker(graph,gpu,stage,classes=6,seed=42,grid_override=None):
 torch.cuda.set_device(gpu);torch.set_num_threads(2);assert torch.cuda.is_available()
 started=time.time();budget=3600 if stage=='smoke' else 19800
 root=Path('/kaggle/working')/(f'graph_task{classes}_seed{seed}_'+stage)/graph;root.mkdir(parents=True,exist_ok=True)
 feature=next((p for p in Path('/kaggle/input').rglob('benchmark_features.pt') if file_sha256(p)==FEATURE_HASH),None);assert feature
 data,provenance=prepare(feature,classes);train,dev,test,norm,split=partition(data,5,classes)
 assert [sum(d['n'] for d in p.values()) for p in [train,dev,test]]=={4:[3753,537,1241],6:[5128,682,1623],7:[9989,1109,2610]}[classes]
 for part in [train,dev,test]:
  for d in part.values():
   d['speaker']=torch.tensor(d['speakers'],device='cuda');assert len(d['speaker'])==d['n']
   for k in ['text','audio','visual','labels']:d[k]=torch.as_tensor(d[k],device='cuda')
 widths=[next(iter(train.values()))[k].shape[1] for k in ['text','audio','visual']]
 runtime=dict(device_index=gpu,name=torch.cuda.get_device_name(gpu),gpu_count=torch.cuda.device_count(),torch=torch.__version__,feature_sha256=FEATURE_HASH,split=split,stage=stage,seed=seed,classes=classes,graph=graph)
 (root/'RUNTIME.json').write_text(json.dumps(runtime,indent=2))
 grid=grid_override if grid_override is not None else ([(1,5),(4,20)] if stage=='smoke' else [(h,w) for h in [1,2,3,4] for w in [3,5,10,15,20]])
 results=[]
 for hops,window in grid:
  for variant in VARIANTS:
   assert time.time()-started<budget,'Runtime budget exceeded; do not mark complete'
   random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
   model=GraphNet(widths,graph,variant,hops,window,classes).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.0002);rng=np.random.default_rng(seed)
   folder=root/f'h{hops}_w{window}'/variant;folder.mkdir(parents=True,exist_ok=True)
   probe=next(iter(train.values()));px=[probe[k] for k in ['text','audio','visual']];pm=torch.ones(probe['n'],3,device='cuda');pm[:,1]=0
   model.eval()
   with torch.no_grad():
    expected=model(px,pm,probe['speaker'])['logits'];changed=list(px);changed[1]=px[1]+12345
    assert torch.allclose(expected,model(changed,pm,probe['speaker'])['logits'],atol=1e-7), 'Masked-feature leakage'
    for pattern in [[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,0,1],[0,1,1],[1,1,1]]:
     maskprobe=torch.tensor(pattern,device='cuda').float().expand(probe['n'],-1)
     out=model(px,maskprobe,probe['speaker']);assert torch.isfinite(out['logits']).all()
     perturbed=[v+9999 if not pattern[i] else v for i,v in enumerate(px)]
     assert torch.allclose(out['logits'],model(perturbed,maskprobe,probe['speaker'])['logits'],atol=1e-7)
     if sum(pattern)==0:assert not out['available'].any() and out['gate'].abs().max()==0
   model.train();out=model(px,pm,probe['speaker']);loss=F.cross_entropy(out['logits'],probe['labels'])
   if variant!='no_recovery':loss=loss+.1*model.recovery_loss(px,pm,out)
   opt.zero_grad();loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters());opt.zero_grad()
   best=-1;epochs=1 if stage=='smoke' else 35;begin=time.time()
   for epoch in range(epochs+1):
    assert time.time()-started<budget
    if epoch:
     model.train();keys=sorted(train);random.Random(seed+epoch).shuffle(keys)
     for vid in keys[:2] if stage=='smoke' else keys:
      d=train[vid];x=[d[k] for k in ['text','audio','visual']];m=torch.as_tensor(masks(d['n'],rng),device='cuda');out=model(x,m,d['speaker']);loss=F.cross_entropy(out['logits'],d['labels'])
      if variant!='no_recovery':loss=loss+.1*model.recovery_loss(x,m,out)
      assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
    metric,_=evaluate(model,dev);print(json.dumps(dict(graph=graph,variant=variant,hops=hops,window=window,epoch=epoch,dev_wf1=metric['weighted_f1'],elapsed=time.time()-started)),flush=True)
    if metric['weighted_f1']>best:
     best=metric['weighted_f1'];torch.save(dict(state_dict=model.state_dict(),graph=graph,variant=variant,hops=hops,window=window,widths=widths,seed=seed,classes=classes,epoch=epoch,validation=metric,norm=norm,feature_sha256=FEATURE_HASH),folder/'best.pt')
   ck=torch.load(folder/'best.pt',weights_only=False);model.load_state_dict(ck['state_dict'],strict=True);again,rows=evaluate(model,dev);assert abs(again['weighted_f1']-best)<1e-10
   replay=GraphNet(widths,graph,variant,hops,window,classes).cuda();replay.load_state_dict(ck['state_dict'],strict=True);_,fresh=evaluate(replay,dev)
   assert max(np.max(np.abs(np.asarray(a['probs'])-np.asarray(b['probs']))) for a,b in zip(rows,fresh))==0
   if stage=='smoke':
    for protocol in ['bernoulli','nonempty']:
     _,masked=evaluate(model,dev,.7,protocol);_,masked_replay=evaluate(replay,dev,.7,protocol)
     assert max(np.max(np.abs(np.asarray(a['probs'])-np.asarray(b['probs']))) for a,b in zip(masked,masked_replay))==0
   info=dict(graph=graph,variant=variant,hops=hops,window=window,validation=again,seconds=time.time()-begin,parameters=sum(p.numel() for p in model.parameters()),checkpoint_sha256=file_sha256(folder/'best.pt'),masked_invariance=True,finite8patterns=True,strict_fresh_instance_replay_maxdiff=0)
   (folder/'AUDIT.json').write_text(json.dumps(info,indent=2));(folder/'dev_predictions.json').write_text(json.dumps(rows));results.append(info);(root/'SUMMARY.json').write_text(json.dumps(results,indent=2))
   del model,replay;torch.cuda.empty_cache()
 (root/'COMPLETE.json').write_text(json.dumps(dict(stage=stage,models=len(results),seconds=time.time()-started,test_evaluated=False,classes=classes,seed=seed)))
