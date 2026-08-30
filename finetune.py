#!/usr/bin/env python
import argparse, json
from pathlib import Path
from csi_msrnet.config import load_config
from csi_msrnet.data import load_dataset
from csi_msrnet.factory import build_model
from csi_msrnet.engine import fine_tune
from csi_msrnet.utils import device_from_arg

p=argparse.ArgumentParser()
p.add_argument('--config', required=True)
p.add_argument('--seed', type=int, default=42)
p.add_argument('--model', default='csi_msrnet')
p.add_argument('--label-ratio', type=float, default=1.0)
p.add_argument('--ssl-ckpt', default=None)
p.add_argument('--supervised-augmentation', action='store_true')
p.add_argument('--device', default=None)
a=p.parse_args()
cfg=load_config(a.config)
train_ds,test_ds,_=load_dataset(cfg.dataset,cfg.data_root)
model=build_model(a.model,cfg)
out=Path(cfg.output_dir)/'checkpoints'/a.model/f'ft_ratio{a.label_ratio:g}_seed{a.seed}.pt'
metrics,_,_=fine_tune(model,train_ds,test_ds,cfg,a.seed,device_from_arg(a.device),
                      a.label_ratio,a.ssl_ckpt,a.supervised_augmentation,out)
print(json.dumps(metrics,indent=2))
