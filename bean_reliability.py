"""Error patterns, selective prediction and grouped measurement sensitivity."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import cross_val_predict
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

GROUPS={
    "Size": ["Area","Perimeter","MajorAxisLength","MinorAxisLength","ConvexArea","EquivDiameter"],
    "Outline ratios": ["AspectRation","Eccentricity","Extent","Solidity","roundness","Compactness"],
    "Shape factors": ["ShapeFactor1","ShapeFactor2","ShapeFactor3","ShapeFactor4"],
}
THRESHOLDS=np.array([0,.5,.6,.7,.8,.85,.9,.95,.97,.99])
INK="#322943"
PURPLE="#694476"
OCHRE="#bc7829"
PAPER="#ffffff"

def selective(y, labels, probs, thresholds=THRESHOLDS):
    y=np.asarray(y); labels=np.asarray(labels); probs=np.asarray(probs)
    if probs.shape!=(len(y),len(labels)) or not len(y) or not np.isfinite(probs).all() or (probs<0).any() or not np.allclose(probs.sum(axis=1),1):
        raise ValueError("Invalid probability matrix")
    pred=labels[probs.argmax(axis=1)]
    confidence=probs.max(axis=1)
    rows=[]
    for t in thresholds:
        keep=confidence>=t
        n=int(keep.sum()); correct=int((pred[keep]==y[keep]).sum())
        rows.append({"threshold":float(t),"accepted":n,"coverage":n/len(y),"accuracy":correct/n if n else None})
    return rows

def choose_threshold(rows, target=.95):
    eligible=[r for r in rows if r["accuracy"] is not None and r["accuracy"]>=target]
    return min(eligible,key=lambda r:r["threshold"])["threshold"] if eligible else None

def group_permutation(model,X,y,labels,repeats=6):
    baseline=f1_score(y,model.predict(X),labels=labels,average="macro")
    rng=np.random.default_rng(42); results=[]
    for name,cols in GROUPS.items():
        drops=[]
        for _ in range(repeats):
            shuffled=X.copy()
            shuffled.loc[:,cols]=X[cols].to_numpy()[rng.permutation(len(X))]
            drops.append(float(baseline-f1_score(y,model.predict(shuffled),labels=labels,average="macro")))
        results.append({"group":name,"mean_drop":float(np.mean(drops)),"min_drop":min(drops),"max_drop":max(drops)})
    return results

def render(labels, cm, oof, test, threshold, importance, out):
    fig=plt.figure(figsize=(13,8),facecolor=PAPER)
    fig.text(.07,.94,"DRY BEAN CLASSIFICATION",color=PURPLE,fontsize=12,weight="bold")
    fig.text(.07,.87,"Where the classifier gets it wrong",color=INK,fontsize=27,weight="bold")
    fig.text(.07,.825,"Held-out observations · row-normalised errors and selective prediction",color=INK,fontsize=12)
    ax=fig.add_axes([.10,.22,.43,.52])
    frac=cm/cm.sum(axis=1,keepdims=True)
    off=frac.copy(); np.fill_diagonal(off,np.nan)
    cmap=LinearSegmentedColormap.from_list("error",["#faf7fb","#bc9ac5",PURPLE])
    im=ax.imshow(off,vmin=0,vmax=max(.01,np.nanmax(off)),cmap=cmap)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v=frac[i,j]
            if i==j:
                ax.text(j,i,f"{v:.0%}",ha="center",va="center",color=INK,weight="bold",fontsize=10)
            elif cm[i,j]:
                ax.text(j,i,f"{v:.1%}",ha="center",va="center",color="white" if v>.65*np.nanmax(off) else INK,fontsize=10)
    ax.set_xticks(range(len(labels)),labels,rotation=35,ha="right",fontsize=10)
    ax.set_yticks(range(len(labels)),labels,fontsize=10)
    ax.set_xlabel("Predicted variety");ax.set_ylabel("Actual variety")
    ax.set_title("Correct on the diagonal; errors shaded",loc="left",fontsize=13,weight="bold",color=INK,pad=13)
    ax.spines[:].set_visible(False)
    ax2=fig.add_axes([.62,.29,.31,.44])
    for rows,color,marker,label in [(oof,PURPLE,"o","Training out-of-fold"),(test,OCHRE,"s","Held-out test")]:
        points=[r for r in rows if r["accuracy"] is not None]
        ax2.plot([r["coverage"] for r in points],[r["accuracy"] for r in points],color=color,marker=marker,ms=4,label=label)
    if threshold is not None:
        pt=next(r for r in test if r["threshold"]==threshold)
        if pt["accuracy"] is not None:
            ax2.scatter(pt["coverage"],pt["accuracy"],s=100,facecolors="none",edgecolors=INK,lw=1.5,zorder=5)
    ax2.axhline(.95,ls="--",lw=1,color="#a9a2ad")
    min_cov=min(p["coverage"] for p in oof+test if p["accuracy"] is not None)
    ax2.set(xlim=(max(0,np.floor(min_cov*10)/10-.03),1.03),ylim=(.90,1.005),xlabel="Share of predictions accepted",ylabel="Accuracy among accepted")
    ax2.xaxis.set_major_formatter(PercentFormatter(1));ax2.yaxis.set_major_formatter(PercentFormatter(1))
    ax2.grid(alpha=.18);ax2.spines[["top","right"]].set_visible(False)
    ax2.legend(loc="lower left",fontsize=9,frameon=False)
    ax2.set_title("Accuracy versus coverage",loc="left",fontsize=13,weight="bold",color=INK,pad=13)
    fig.text(.62,.18,"Circle: test result at the training-selected threshold.\nDashed line: 95% training accuracy target.",color=INK,fontsize=10,linespacing=1.5)
    fig.text(.07,.065,"Confidence scores are not calibrated probabilities. Results apply to this held-out partition, not new imaging equipment.",color=INK,fontsize=10)
    fig.savefig(out/"classification_reliability.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5.2),facecolor=PAPER)
    fig.subplots_adjust(left=.22,right=.90,top=.68,bottom=.23)
    fig.text(.07,.92,"MEASUREMENT SENSITIVITY",fontsize=11,weight="bold",color=PURPLE)
    fig.text(.07,.81,"Sensitivity to groups of measurements",fontsize=22,weight="bold",color=INK)
    for i,r in enumerate(importance):
        ax.plot([r["min_drop"],r["max_drop"]],[i,i],lw=2,color=PURPLE)
        ax.scatter(r["mean_drop"],i,s=85,color=OCHRE,zorder=3)
    ax.set_yticks(range(len(importance)),[r["group"] for r in importance]);ax.invert_yaxis()
    ax.axvline(0,color="#aaa",lw=1);ax.set_xlabel("Decrease in held-out macro F1")
    ax.grid(axis="x",alpha=.2);ax.spines[["top","right"]].set_visible(False)
    fig.text(.07,.07,"Dots: mean of six permutations. Lines: observed range, not confidence intervals.\nShuffling correlated measurements can create unrealistic feature combinations.",fontsize=10,color=INK)
    fig.savefig(out/"measurement_sensitivity.png",dpi=160);plt.close(fig)

def run_reliability(model, Xtr,ytr,Xte,yte,cv,labels,out):
    from sklearn.base import clone
    oof_prob=cross_val_predict(clone(model),Xtr,ytr,cv=cv,method="predict_proba")
    if list(model.classes_)!=list(labels): raise ValueError("Probability columns do not match labels")
    test_prob=model.predict_proba(Xte)
    oof=selective(ytr,labels,oof_prob)
    test=selective(yte,labels,test_prob)
    threshold=choose_threshold(oof)
    cm=confusion_matrix(yte,model.predict(Xte),labels=labels)
    importance=group_permutation(model,Xte,yte,labels)
    off=[{"actual":a,"predicted":b,"count":int(cm[i,j])} for i,a in enumerate(labels) for j,b in enumerate(labels) if i!=j]
    off.sort(key=lambda r:-r["count"])
    y=np.asarray(yte); pred=np.asarray(labels)[test_prob.argmax(axis=1)]
    accepted=test_prob.max(axis=1)>=threshold if threshold is not None else np.zeros(len(y),dtype=bool)
    per_class=[]
    for label in labels:
        mask=y==label; keep=mask & accepted; n=int(keep.sum())
        per_class.append({"class":label,"total":int(mask.sum()),"accepted":n,"coverage":float(n/mask.sum()),"accuracy":float((pred[keep]==y[keep]).mean()) if n else None})
    assert sum(row["accepted"] for row in per_class)==int(accepted.sum())
    pd.DataFrame(per_class).to_csv(out/"class_coverage.csv",index=False)
    result={"class_coverage":per_class,"labels":list(labels),"confusion":cm.tolist(),"largest_errors":off[:5],"threshold":threshold,
        "training_curve":oof,"test_curve":test,"group_permutation":importance,
        "training_at_threshold":next((r for r in oof if r["threshold"]==threshold),None),
        "test_at_threshold":next((r for r in test if r["threshold"]==threshold),None)}
    (out/"reliability.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    pd.DataFrame(oof).to_csv(out/"training_selective.csv",index=False)
    pd.DataFrame(test).to_csv(out/"test_selective.csv",index=False)
    pd.DataFrame(importance).to_csv(out/"measurement_sensitivity.csv",index=False)
    print("RELIABILITY_SUMMARY "+json.dumps(result,allow_nan=False),flush=True)
    render(labels,cm,oof,test,threshold,importance,out)
