#!/usr/bin/env python
"""Five-run full-label experiment for CSI-MSRNet."""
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
p.add_argument('--skip-pretrain',action='store_true')
a=p.parse_args()
cfg=load_config(a.config); device=device_from_arg(a.device)
train_ds,test_ds,stats=load_dataset(cfg.dataset,cfg.data_root)
rows=[]
for seed in cfg.seeds:
    ssl=Path(cfg.output_dir)/'checkpoints'/'csi_msrnet'/f'ssl_seed{seed}.pt'
    if not a.skip_pretrain or not ssl.exists():
        pretrain(build_model('csi_msrnet',cfg),train_ds,cfg,seed,device,ssl)
    ft=Path(cfg.output_dir)/'checkpoints'/'csi_msrnet'/f'ft_ratio1_seed{seed}.pt'
    m,_,_=fine_tune(build_model('csi_msrnet',cfg),train_ds,test_ds,cfg,seed,device,1.0,ssl,False,ft)
    m['method']='CSI-MSRNet'; m['dataset']=cfg.dataset; rows.append(m)
out=ensure_dir(Path(cfg.output_dir)/'results')
df=pd.DataFrame(rows); df.to_csv(out/'full_label_runs.csv',index=False)
summarize_runs(df,['dataset','method','label_ratio']).to_csv(out/'full_label_summary.csv',index=False)
print(df); print('\nSummary\n',summarize_runs(df,['dataset','method','label_ratio']))
