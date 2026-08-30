#!/usr/bin/env python
import argparse, json
from pathlib import Path
import torch, psutil, os
from csi_msrnet.config import load_config
from csi_msrnet.data import load_dataset
from csi_msrnet.factory import build_model
from csi_msrnet.engine import measure_latency
from csi_msrnet.utils import device_from_arg, save_json

p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--device',default=None); p.add_argument('--model',default='csi_msrnet')
a=p.parse_args(); cfg=load_config(a.config); device=device_from_arg(a.device)
train_ds,_,_=load_dataset(cfg.dataset,cfg.data_root); x,_=train_ds[0]; x=x.unsqueeze(0)
model=build_model(a.model,cfg)
params=sum(p.numel() for p in model.parameters())
flops=None
try:
    from fvcore.nn import FlopCountAnalysis
    flops=float(FlopCountAnalysis(model.eval(),x).total())
except Exception as e:
    flop_error=str(e)
model=model.to(device)
if device.type=='cuda':
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
lat=measure_latency(model,x,device)
with torch.no_grad(): _=model(x.to(device))
peak_gpu = torch.cuda.max_memory_allocated(device)/1024**2 if device.type=='cuda' else None
result={'dataset':cfg.dataset,'model':a.model,'parameters':params,'parameters_M':params/1e6,
        'flops':flops,'flops_M':None if flops is None else flops/1e6,
        'latency_ms_per_sample':lat,'peak_gpu_memory_MB':peak_gpu,
        'model_file_size_MB':None}
out=Path(cfg.output_dir)/'results'/f'complexity_{a.model}.json'; out.parent.mkdir(parents=True,exist_ok=True)
tmp=out.with_suffix('.weights.pt'); torch.save(model.state_dict(),tmp); result['model_file_size_MB']=tmp.stat().st_size/1024**2; tmp.unlink()
save_json(result,out); print(json.dumps(result,indent=2))
