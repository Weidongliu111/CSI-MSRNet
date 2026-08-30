#!/usr/bin/env python
"""Individual CSI augmentation ablation using SSL pretraining."""
import argparse
from copy import deepcopy
from pathlib import Path
import pandas as pd
from csi_msrnet.config import load_config
from csi_msrnet.data import load_dataset
from csi_msrnet.factory import build_csi_msrnet
from csi_msrnet.engine import pretrain, fine_tune
from csi_msrnet.analysis import summarize_runs
from csi_msrnet.utils import device_from_arg, ensure_dir

p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--device',default=None)
a=p.parse_args(); base=load_config(a.config); device=device_from_arg(a.device)
train_ds,test_ds,_=load_dataset(base.dataset,base.data_root)
ops=['none','temporal_scale','amplitude','temporal_mask','subcarrier_dropout','antenna_mask','combined']
rows=[]
for op in ops:
    cfg=deepcopy(base)
    # Configure view construction. For a single op, request one transform/view.
    if op!='combined':
        cfg.augment.transforms_per_view = 1 if op!='none' else 0
        for n in ['temporal_scale','amplitude','temporal_mask','subcarrier_dropout','antenna_mask']:
            setattr(cfg.augment,'p_'+n, 1.0 if n==op else 0.0)
    for seed in cfg.seeds:
        ssl=Path(cfg.output_dir)/'checkpoints'/'aug_ablation'/f'{op}_seed{seed}.pt'
        if op=='none':
            # identity views are allowed for this control
            cfg.augment.transforms_per_view=0
        pretrain(build_csi_msrnet(cfg),train_ds,cfg,seed,device,ssl)
        m,_,_=fine_tune(build_csi_msrnet(cfg),train_ds,test_ds,cfg,seed,device,1.0,ssl,False,None)
        m.update(method=op,dataset=cfg.dataset); rows.append(m)
out=ensure_dir(Path(base.output_dir)/'results')
df=pd.DataFrame(rows); df.to_csv(out/'augmentation_ablation_runs.csv',index=False)
summary=summarize_runs(df,['dataset','method','label_ratio']); summary.to_csv(out/'augmentation_ablation_summary.csv',index=False)
print(summary)
