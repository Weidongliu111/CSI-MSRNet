#!/usr/bin/env python
"""Reviewer-ready low-label evaluation: stratified resampling for five seeds."""
import argparse
from pathlib import Path
import pandas as pd
from csi_msrnet.config import load_config
from csi_msrnet.data import load_dataset
from csi_msrnet.factory import build_model
from csi_msrnet.engine import pretrain, fine_tune
from csi_msrnet.analysis import summarize_runs, paired_seed_tests
from csi_msrnet.utils import device_from_arg, ensure_dir

p=argparse.ArgumentParser()
p.add_argument('--config',required=True)
p.add_argument('--device',default=None)
p.add_argument('--methods',nargs='+',default=['cnn5','supervised_ms','csi_msrnet'])
a=p.parse_args(); cfg=load_config(a.config); device=device_from_arg(a.device)
train_ds,test_ds,_=load_dataset(cfg.dataset,cfg.data_root)
out=ensure_dir(Path(cfg.output_dir)/'results'); rows=[]

for seed in cfg.seeds:
    ssl=Path(cfg.output_dir)/'checkpoints'/'csi_msrnet'/f'ssl_seed{seed}.pt'
    if 'csi_msrnet' in a.methods and not ssl.exists():
        pretrain(build_model('csi_msrnet',cfg),train_ds,cfg,seed,device,ssl)
    for ratio in cfg.label_ratios:
        if 'cnn5' in a.methods:
            m,_,_=fine_tune(build_model('cnn5',cfg),train_ds,test_ds,cfg,seed,device,ratio,None,False,None)
            m.update(method='CNN-5',dataset=cfg.dataset); rows.append(m)
        if 'supervised_ms' in a.methods:
            # same CSI-MSRNet encoder/classifier but no SSL pretraining
            m,_,_=fine_tune(build_model('csi_msrnet',cfg),train_ds,test_ds,cfg,seed,device,ratio,None,False,None)
            m.update(method='Supervised-MS',dataset=cfg.dataset); rows.append(m)
        if 'csi_msrnet' in a.methods:
            m,_,_=fine_tune(build_model('csi_msrnet',cfg),train_ds,test_ds,cfg,seed,device,ratio,ssl,False,None)
            m.update(method='CSI-MSRNet',dataset=cfg.dataset); rows.append(m)

df=pd.DataFrame(rows); df.to_csv(out/'low_label_runs.csv',index=False)
summary=summarize_runs(df,['dataset','method','label_ratio']); summary.to_csv(out/'low_label_summary.csv',index=False)
tests=paired_seed_tests(df,'CSI-MSRNet','Supervised-MS'); tests.to_csv(out/'low_label_paired_ttests.csv',index=False)
print(summary); print('\nPaired tests\n',tests)
