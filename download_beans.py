"""Fetch the attributed public UCI source as a separate reproducible dataset."""
from pathlib import Path
from urllib.request import urlopen
import io,zipfile
import pandas as pd
URL="https://archive.ics.uci.edu/ml/machine-learning-databases/00602/DryBeanDataset.zip"
out=Path("data");out.mkdir(exist_ok=True);target=out/"dry_bean.csv"
with urlopen(URL,timeout=90) as r:
    content=r.read(15_000_001)
if len(content)>15_000_000:raise ValueError("Unexpected archive size")
with zipfile.ZipFile(io.BytesIO(content)) as z:
    names=[n for n in z.namelist() if n.lower().endswith("dry_bean_dataset.xlsx")]
    if len(names)!=1:raise ValueError("Unexpected archive contents")
    f=pd.read_excel(io.BytesIO(z.read(names[0])))
if len(f)!=13611 or f.shape[1]!=17:raise ValueError("Unexpected dataset dimensions")
f.to_csv(target,index=False)
print("Downloaded UCI dataset:",f.shape)
