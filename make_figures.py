#!/usr/bin/env python
"""Create confusion matrix, t-SNE, low-label and robustness figures."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from csi_msrnet.config import load_config
from csi_msrnet.data import load_dataset
from csi_msrnet.factory import build_model
from csi_msrnet.metrics import normalized_confusion
from csi_msrnet.utils import device_from_arg, ensure_dir


def load_ckpt(model, path):
    obj=torch.load(path,map_location='cpu'); model.load_state_dict(obj['model'],strict=False); return model

@torch.no_grad()
def collect(model,ds,device,batch=128):
    loader=DataLoader(ds,batch_size=batch,shuffle=False,num_workers=0)
    ys=[]; ps=[]; hs=[]; model.eval().to(device)
    for x,y in loader:
        x=x.to(device); h=model.encode(x) if hasattr(model,'encode') else None
        logits=model(x); ys.append(y.numpy()); ps.append(logits.argmax(1).cpu().numpy())
        if h is not None: hs.append(h.cpu().numpy())
    return np.concatenate(ys),np.concatenate(ps),None if not hs else np.concatenate(hs)

p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--device',default=None)
p.add_argument('--seed',type=int,default=42); p.add_argument('--checkpoint',default=None); p.add_argument('--model',default='csi_msrnet')
a=p.parse_args(); cfg=load_config(a.config); device=device_from_arg(a.device); _,test_ds,_=load_dataset(cfg.dataset,cfg.data_root)
ckpt=Path(a.checkpoint) if a.checkpoint else Path(cfg.output_dir)/'checkpoints'/a.model/f'ft_ratio1_seed{a.seed}.pt'
model=load_ckpt(build_model(a.model,cfg),ckpt); y,pred,h=collect(model,test_ds,device,cfg.batch_size)
out=ensure_dir(Path(cfg.output_dir)/'figures')
cm=normalized_confusion(y,pred,labels=np.arange(cfg.num_classes))
fig=plt.figure(figsize=(6,5)); ax=fig.add_subplot(111); im=ax.imshow(cm,aspect='auto'); fig.colorbar(im,ax=ax)
ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(f'{cfg.dataset} normalized confusion matrix')
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]): ax.text(j,i,f'{cm[i,j]:.2f}',ha='center',va='center',fontsize=7)
fig.tight_layout(); fig.savefig(out/f'confusion_seed{a.seed}.png',dpi=300); plt.close(fig)

if h is not None:
    emb=TSNE(n_components=2,perplexity=min(30,max(5,len(h)//20)),init='pca',learning_rate='auto',random_state=a.seed).fit_transform(h)
    fig=plt.figure(figsize=(6,5)); ax=fig.add_subplot(111); sc=ax.scatter(emb[:,0],emb[:,1],c=y,s=8)
    ax.set_title('t-SNE of learned CSI features (qualitative)'); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(out/f'tsne_seed{a.seed}.png',dpi=300); plt.close(fig)
print(out)
