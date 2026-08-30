#!/usr/bin/env python
"""Protocol-matched SSL baseline experiments.

Note: dualconfi_ref and arc_ref are clean-room reference baselines implementing
published high-level principles, not copied original source code. For a journal
claim of exact reproduction, replace/adapt them against the authors' official
implementation if available and document the provenance/version.
"""
import argparse
from pathlib import Path
import pandas as pd
from csi_msrnet.config import load_config
from csi_msrnet.data import load_dataset
from csi_msrnet.factory import build_model
from csi_msrnet.engine import pretrain, fine_tune
from csi_msrnet.analysis import summarize_runs
from csi_msrnet.utils import device_from_arg, ensure_dir

p=argparse.ArgumentParser()
p.add_argument('--config',required=True)
p.add_argument('--device',default=None)
p.add_argument('--models',nargs='+',default=['simclr_csi','dualconfi_ref','arc_ref','csi_msrnet'])
a=p.parse_args(); cfg=load_config(a.config); device=device_from_arg(a.device)
train_ds,test_ds,_=load_dataset(cfg.dataset,cfg.data_root)
rows=[]
for name in a.models:
    for seed in cfg.seeds:
        model=build_model(name,cfg)
        ssl=Path(cfg.output_dir)/'checkpoints'/name/f'ssl_seed{seed}.pt'
        # SimCLR/dual-stream/ARC reference use only NT-Xent here; proposed uses consistency term.
        lam = cfg.consistency_lambda if name=='csi_msrnet' else 0.0
        pretrain(model,train_ds,cfg,seed,device,ssl,consistency_lambda=lam)
        m,_,_=fine_tune(build_model(name,cfg),train_ds,test_ds,cfg,seed,device,1.0,ssl,False,None)
        m.update(method=name,dataset=cfg.dataset); rows.append(m)
out=ensure_dir(Path(cfg.output_dir)/'results')
df=pd.DataFrame(rows); df.to_csv(out/'ssl_baseline_runs.csv',index=False)
summary=summarize_runs(df,['dataset','method','label_ratio']); summary.to_csv(out/'ssl_baseline_summary.csv',index=False)
print(summary)
