#!/usr/bin/env python
"""Component, consistency-loss, lambda and temperature ablations."""
import argparse
from pathlib import Path
import pandas as pd
from csi_msrnet.config import load_config
from csi_msrnet.data import load_dataset
from csi_msrnet.factory import build_csi_msrnet
from csi_msrnet.engine import pretrain, fine_tune
from csi_msrnet.analysis import summarize_runs
from csi_msrnet.utils import device_from_arg, ensure_dir

p=argparse.ArgumentParser()
p.add_argument('--config',required=True)
p.add_argument('--device',default=None)
p.add_argument('--mode',choices=['components','consistency','lambda','temperature'],default='components')
a=p.parse_args(); cfg=load_config(a.config); device=device_from_arg(a.device)
train_ds,test_ds,_=load_dataset(cfg.dataset,cfg.data_root)
rows=[]; out=ensure_dir(Path(cfg.output_dir)/'results')

if a.mode=='components':
    variants=[
        ('Temporal-MS', dict(use_temporal=True,use_subcarrier=False,use_ema=False), False, False),
        ('Temporal-Subcarrier-MS', dict(use_temporal=True,use_subcarrier=True,use_ema=False), False, False),
        ('+EMA', dict(use_temporal=True,use_subcarrier=True,use_ema=True), False, False),
        ('+CSI-aware supervised augmentation', dict(use_temporal=True,use_subcarrier=True,use_ema=True), False, True),
        ('Full CSI-MSRNet', dict(use_temporal=True,use_subcarrier=True,use_ema=True), True, False),
    ]
    for seed in cfg.seeds:
        for label,kw,use_ssl,sup_aug in variants:
            ssl=None
            if use_ssl:
                ssl=Path(cfg.output_dir)/'checkpoints'/'ablation'/f'full_ssl_seed{seed}.pt'
                pretrain(build_csi_msrnet(cfg,**kw),train_ds,cfg,seed,device,ssl)
            m,_,_=fine_tune(build_csi_msrnet(cfg,**kw),train_ds,test_ds,cfg,seed,device,1.0,ssl,sup_aug,None)
            m.update(method=label,dataset=cfg.dataset); rows.append(m)

elif a.mode=='consistency':
    for lam,label in [(0.0,'Contrastive only'),(cfg.consistency_lambda,'Contrastive + consistency')]:
        for seed in cfg.seeds:
            ssl=Path(cfg.output_dir)/'checkpoints'/'ablation'/f'lambda{lam:g}_seed{seed}.pt'
            pretrain(build_csi_msrnet(cfg),train_ds,cfg,seed,device,ssl,consistency_lambda=lam)
            m,_,_=fine_tune(build_csi_msrnet(cfg),train_ds,test_ds,cfg,seed,device,1.0,ssl,False,None)
            m.update(method=label,lambda_value=lam,dataset=cfg.dataset); rows.append(m)

elif a.mode=='lambda':
    for lam in [0.0,0.05,0.10,0.20,0.50]:
        for seed in cfg.seeds:
            ssl=Path(cfg.output_dir)/'checkpoints'/'ablation'/f'lambda{lam:g}_seed{seed}.pt'
            pretrain(build_csi_msrnet(cfg),train_ds,cfg,seed,device,ssl,consistency_lambda=lam)
            m,_,_=fine_tune(build_csi_msrnet(cfg),train_ds,test_ds,cfg,seed,device,1.0,ssl,False,None)
            m.update(method=f'lambda={lam:g}',lambda_value=lam,dataset=cfg.dataset); rows.append(m)

elif a.mode=='temperature':
    original=cfg.temperature
    for tau in [0.10,0.20,0.50,1.00]:
        cfg.temperature=tau
        for seed in cfg.seeds:
            ssl=Path(cfg.output_dir)/'checkpoints'/'ablation'/f'tau{tau:g}_seed{seed}.pt'
            pretrain(build_csi_msrnet(cfg),train_ds,cfg,seed,device,ssl)
            m,_,_=fine_tune(build_csi_msrnet(cfg),train_ds,test_ds,cfg,seed,device,1.0,ssl,False,None)
            m.update(method=f'tau={tau:g}',temperature=tau,dataset=cfg.dataset); rows.append(m)
    cfg.temperature=original

df=pd.DataFrame(rows); df.to_csv(out/f'ablation_{a.mode}_runs.csv',index=False)
summary=summarize_runs(df,['dataset','method','label_ratio']); summary.to_csv(out/f'ablation_{a.mode}_summary.csv',index=False)
print(summary)
