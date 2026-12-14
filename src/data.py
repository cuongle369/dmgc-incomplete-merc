import json,copy
from pathlib import Path
import numpy as np
import torch
from .features import file_sha256
_pin=Path(__file__).parent/'pin.json'
FEATURE_HASH=json.loads(_pin.read_text())['feature_sha256'] if _pin.exists() else None
def prepare(path,classes):
 if FEATURE_HASH is None:raise ValueError('Use train.py for standalone training with manifest validation')
 assert file_sha256(path)==FEATURE_HASH
 b=torch.load(path,map_location='cpu',weights_only=True);assert b['schema']=='author-benchmark-bank-v2'
 ds=copy.deepcopy(b['tasks'][str(classes)])
 for d in ds.values():
  d['n']=len(d['labels']);d['labels']=np.asarray(d['labels'],dtype=np.int64)
  for m in ['text','audio','visual']:d[m]=np.asarray(d[m],dtype=np.float32);assert np.isfinite(d[m]).all()
 return ds,{k:v for k,v in b.items() if k!='tasks'}
def partition(data,fold,classes):
 assert fold==5
 parts=[{v:copy.deepcopy(d) for v,d in data.items() if d['split']==s} for s in ['train','dev','test']]
 audit={s:dict(dialogues=list(p),utterance_ids=[u for d in p.values() for u in d['utterance_ids']],count=sum(d['n'] for d in p.values()),class_distribution=np.bincount(np.concatenate([d['labels'] for d in p.values()]),minlength=classes).tolist()) for s,p in zip(['train','validation','test'],parts)}
 for a,b in [('train','validation'),('train','test'),('validation','test')]:assert not set(audit[a]['utterance_ids'])&set(audit[b]['utterance_ids'])
 norm={}
 for m in ['text','audio','visual']:
  x=np.concatenate([d[m] for d in parts[0].values()]).astype(np.float64);mean=x.mean(0).astype(np.float32);std=x.std(0).clip(1e-6).astype(np.float32);norm[m]=dict(mean=torch.from_numpy(mean),std=torch.from_numpy(std))
  for p in parts:
   for d in p.values():
    zero=(d[m]==0).all(1);d[m]=(d[m]-mean)/std;d[m][zero]=0
 audit.update(protocol='Humanconfirmedbenchmarkv2;IEfixedSession5/10percentdialoguevalsplitseed42;MELDofficial',leakage_checks_passed=True,normalization_fit='trainonly;authorzero rows retained;zeros are not naturalmask')
 return *parts,norm,audit
