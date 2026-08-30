#!/usr/bin/env python
import argparse
from pathlib import Path
import pandas as pd
from csi_msrnet.analysis import summarize_runs
p=argparse.ArgumentParser(); p.add_argument('csv'); p.add_argument('--group',nargs='+',default=['dataset','method','label_ratio'])
a=p.parse_args(); df=pd.read_csv(a.csv); print(summarize_runs(df,a.group).to_string(index=False))
