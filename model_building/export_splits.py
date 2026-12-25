"""Provide the conventional Xtrain/Xtest/ytrain/ytest files in addition to rich partitions."""
from pathlib import Path
import pandas as pd
from model_building.common import FEATURES,TARGET,ART
for name in ("train","test"):
    d=pd.read_csv(ART/f"{name}.csv")
    d[FEATURES].to_csv(ART/f"X{name}.csv",index=False)
    d[[TARGET]].to_csv(ART/f"y{name}.csv",index=False)
    print(f"Saved X{name}.csv and y{name}.csv — {len(d)} records",flush=True)
