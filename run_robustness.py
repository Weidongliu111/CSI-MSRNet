#!/usr/bin/env python
"""Controlled synthetic corruption evaluation for amplitude noise/subcarrier loss."""
import argparse
from pathlib import Path
import pandas as pd
import torch
from csi_msrnet.config import load_config
from csi_msrnet.data import load_dataset
from csi_msrnet.factory import build_model
from csi_msrnet.engine import evaluate_corruption
from csi_msrnet.analysis import summarize_runs
from csi_msrnet.utils import device_from_arg, ensure_dir

p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--device',default=None)
p.add_argument('--model',default='csi_msrnet'); a=p.parse_args()
cfg=load_config(a.config); device=device_from_arg(a.device)
_,test_ds,_=load_dataset(cfg.dataset,cfg.data_root); rows=[]
for seed in cfg.seeds:
    ckpt=Path(cfg.output_dir)/'checkpoints'/a.model/f'ft_ratio1_seed{seed}.pt'
    if not ckpt.exists(): raise FileNotFoundError(f'Missing fine-tuned checkpoint: {ckpt}')
    model=build_model(a.model,cfg)
    state=torch.load(ckpt,map_location='cpu')['model']; model.load_state_dict(state,strict=False); model.to(device)
    for sigma in [0.00,0.02,0.05,0.10]:
        m=evaluate_corruption(model,test_ds,cfg,device,noise_std=sigma,subcarrier_drop=0.0)
        m.update(seed=seed,corruption='amplitude_noise',severity=sigma,method=a.model,dataset=cfg.dataset); rows.append(m)
    for ratio in [0.00,0.10,0.20,0.30]:
        m=evaluate_corruption(model,test_ds,cfg,device,noise_std=0.0,subcarrier_drop=ratio)
        m.update(seed=seed,corruption='subcarrier_loss',severity=ratio,method=a.model,dataset=cfg.dataset); rows.append(m)
out=ensure_dir(Path(cfg.output_dir)/'results')
df=pd.DataFrame(rows); df.to_csv(out/f'robustness_{a.model}_runs.csv',index=False)
summary=summarize_runs(df,['dataset','method','corruption','severity']); summary.to_csv(out/f'robustness_{a.model}_summary.csv',index=False)
print(summary)
