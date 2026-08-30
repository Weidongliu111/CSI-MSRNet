#!/usr/bin/env python
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('--low-label'); p.add_argument('--robustness'); p.add_argument('--out',default='./plots')
a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
if a.low_label:
    df=pd.read_csv(a.low_label)
    for dataset,g in df.groupby('dataset'):
        fig=plt.figure(figsize=(6,4)); ax=fig.add_subplot(111)
        for method,m in g.groupby('method'):
            ax.errorbar(m.label_ratio*100,m.accuracy_mean,yerr=m.accuracy_sd,marker='o',label=method)
        ax.set_xlabel('Labeled training data (%)'); ax.set_ylabel('Accuracy (%)'); ax.legend(); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(out/f'low_label_{dataset}.png',dpi=300); plt.close(fig)
if a.robustness:
    df=pd.read_csv(a.robustness)
    for (dataset,corr),g in df.groupby(['dataset','corruption']):
        fig=plt.figure(figsize=(6,4)); ax=fig.add_subplot(111)
        for method,m in g.groupby('method'):
            ax.errorbar(m.severity,m.accuracy_mean,yerr=m.accuracy_sd,marker='o',label=method)
        ax.set_xlabel('Severity'); ax.set_ylabel('Accuracy (%)'); ax.set_title(corr); ax.legend(); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(out/f'robustness_{dataset}_{corr}.png',dpi=300); plt.close(fig)
