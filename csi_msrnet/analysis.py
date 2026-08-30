from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel


def summarize_runs(df: pd.DataFrame, group_cols):
    metrics = [c for c in ["accuracy","macro_precision","macro_recall","macro_f1"] if c in df.columns]
    rows = []
    for key, g in df.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple): key = (key,)
        row = {c:v for c,v in zip(group_cols,key)}
        for m in metrics:
            row[m+"_mean"] = g[m].mean()
            row[m+"_sd"] = g[m].std(ddof=1)
        row["n_runs"] = len(g)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_seed_tests(df, method_a, method_b, ratios=(0.01,0.05,0.10)):
    out=[]
    for ratio in ratios:
        a=df[(df.method==method_a)&(df.label_ratio==ratio)][["seed","accuracy"]]
        b=df[(df.method==method_b)&(df.label_ratio==ratio)][["seed","accuracy"]]
        m=a.merge(b,on="seed",suffixes=("_a","_b"))
        if len(m)>=2:
            stat,p=ttest_rel(m.accuracy_a,m.accuracy_b)
            out.append({"label_ratio":ratio,"method_a":method_a,"method_b":method_b,
                        "t":stat,"p":p,"n_pairs":len(m)})
    return pd.DataFrame(out)
