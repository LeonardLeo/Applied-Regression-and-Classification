"""Predict a bean class from 16 previously extracted geometric features."""
import argparse,json,math
from pathlib import Path
import pandas as pd
import joblib
from bean_analysis import FEATURES,ROOT
def inputs(values):
    if not isinstance(values,dict) or set(values)!=set(FEATURES):raise ValueError("Supply exactly the 16 documented features.")
    for v in values.values():
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):raise ValueError("Features must be finite numbers.")
    return pd.DataFrame([[values[c] for c in FEATURES]],columns=FEATURES)
def prediction(m,x,threshold):
    probs=m.predict_proba(x)[0]
    index=int(probs.argmax())
    return {"class":str(m.classes_[index]),"confidence_score":float(probs[index]),
        "accepted":bool(probs[index]>=threshold) if threshold is not None else False,
        "threshold":threshold,"scores":{str(k):float(v) for k,v in zip(m.classes_,probs)}}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("measurements",type=Path);a=p.parse_args()
    m=joblib.load(ROOT/"results/bean_classifier.joblib")
    x=inputs(json.loads(a.measurements.read_text()))
    summary=json.loads((ROOT/"results/reliability.json").read_text())
    print(json.dumps(prediction(m,x,summary["threshold"])))
