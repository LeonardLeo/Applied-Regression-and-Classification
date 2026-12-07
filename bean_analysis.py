"""Multiclass classification using the public UCI Dry Bean dataset."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np,pandas as pd
import joblib
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score
from sklearn.metrics import classification_report,confusion_matrix,ConfusionMatrixDisplay
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
FEATURES=["Area","Perimeter","MajorAxisLength","MinorAxisLength","AspectRation","Eccentricity","ConvexArea","EquivDiameter","Extent","Solidity","roundness","Compactness","ShapeFactor1","ShapeFactor2","ShapeFactor3","ShapeFactor4"]
def clean(f):
    if not set(FEATURES+["Class"]).issubset(f):raise ValueError("Missing dataset columns")
    f=f[FEATURES+["Class"]].copy()
    for c in FEATURES:f[c]=pd.to_numeric(f[c],errors="raise")
    if f.Class.isna().any() or not np.isfinite(f[FEATURES].to_numpy()).all():raise ValueError("Invalid input")
    f.Class=f.Class.astype(str).str.strip().str.upper()
    conflict=f.groupby(FEATURES,dropna=False).Class.transform("nunique")>1
    q={"source_rows":len(f),"conflicting_rows":int(conflict.sum())}
    f=f.loc[~conflict];dup=f.duplicated(FEATURES)
    q["duplicate_rows"]=int(dup.sum());f=f.loc[~dup].reset_index(drop=True)
    q["usable_rows"]=len(f);q["class_counts"]=f.Class.value_counts().to_dict()
    return f,q
def models():
    return {"majority":DummyClassifier(strategy="most_frequent"),"scaled_logistic":make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight="balanced",random_state=42)),"random_forest":RandomForestClassifier(n_estimators=160,min_samples_leaf=2,class_weight="balanced_subsample",random_state=42,n_jobs=2),"hist_gradient_boosting":HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,l2_regularization=1,random_state=42)}
def run(path,out):
    raw=pd.read_csv(path);f,q=clean(raw);X=f[FEATURES];y=f.Class
    tr,te=train_test_split(np.arange(len(f)),test_size=.25,stratify=y,random_state=42)
    cv=StratifiedKFold(3,shuffle=True,random_state=42)
    scores={};reports={};predictions={};labels=sorted(y.unique())
    for name,m in models().items():
        scores[name]=cross_val_score(m,X.iloc[tr],y.iloc[tr],cv=cv,scoring="f1_macro").tolist()
        m.fit(X.iloc[tr],y.iloc[tr]);pred=m.predict(X.iloc[te]);predictions[name]=pred
        reports[name]=classification_report(y.iloc[te],pred,labels=labels,output_dict=True,zero_division=0)
    best=max(scores,key=lambda n:np.mean(scores[n]))
    out.mkdir(parents=True,exist_ok=True)
    chosen=models()[best].fit(X.iloc[tr],y.iloc[tr])
    joblib.dump(chosen,out/"bean_classifier.joblib")
    loaded=joblib.load(out/"bean_classifier.joblib")
    np.testing.assert_array_equal(loaded.predict(X.iloc[te]),predictions[best])
    report={"quality":q,"source_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"training_rows":len(tr),"test_rows":len(te),"cv_macro_f1":scores,"selected_by_training_cv":best,"test_reports":reports}
    (out/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    fig,ax=plt.subplots(figsize=(8,6),constrained_layout=True)
    ConfusionMatrixDisplay(confusion_matrix(y.iloc[te],predictions[best],labels=labels),display_labels=labels).plot(ax=ax,cmap="Purples",colorbar=False,xticks_rotation=30)
    ax.set_title("Held-out confusion matrix · "+best.replace("_"," "));fig.savefig(out/"confusion_matrix.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5),constrained_layout=True)
    ax.barh(list(scores),[reports[n]["macro avg"]["f1-score"] for n in scores],color="#694476");ax.set(title="Held-out macro F1 by fixed classifier",xlim=(0,1),xlabel="Macro F1");fig.savefig(out/"model_comparison.png",dpi=160);plt.close(fig)
    print(json.dumps(report,indent=2))
    from bean_reliability import run_reliability
    run_reliability(chosen,X.iloc[tr],y.iloc[tr],X.iloc[te],y.iloc[te],cv,labels,out)
    from predict_bean import prediction,inputs
    threshold=json.loads((out/"reliability.json").read_text())["threshold"]
    sample=X.iloc[te[0]].to_dict()
    decision=prediction(loaded,inputs(sample),threshold)
    assert decision["class"]==predictions[best][0]
    assert abs(sum(decision["scores"].values())-1)<1e-9
    assert decision["accepted"]==(decision["confidence_score"]>=threshold if threshold is not None else False)
    (out/"example_measurements.json").write_text(json.dumps(sample,indent=2)+"\n")
    print("Verified prediction from saved classifier on a held-out record.")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,default=ROOT/"data/dry_bean.csv");p.add_argument("--output",type=Path,default=ROOT/"results");a=p.parse_args();run(a.data,a.output)
